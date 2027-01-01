"""Process-wide DBOS runtime configuration and lifecycle."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

from ._dbos import load_dbos
from .exceptions import DurableError
from .serializer import CloudpickleSerializer

if TYPE_CHECKING:
    from dbos import DBOS, DBOSClient, Serializer

DEFAULT_APP_NAME = "dspy-agent-tools"


def _otel_tracer_provider_configured() -> bool:
    """Return whether a real OpenTelemetry ``TracerProvider`` is installed."""
    if find_spec("opentelemetry") is None:
        return False
    from opentelemetry import trace

    return not isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider)


def _live_instance() -> DBOS | None:
    """Return the process-wide DBOS instance, if one has been constructed.

    DBOS is a singleton. Once any code in the process has called
    ``DBOS(config=...)``, that instance owns the application name, system
    database, and serializer; a second configuration is silently ignored.
    Durable therefore adopts the live instance instead of constructing one.
    """
    try:
        from dbos._dbos import _dbos_global_instance
    except ImportError:  # pragma: no cover - DBOS is installed when this runs
        return None
    return _dbos_global_instance


@dataclass
class RuntimeConfig:
    name: str = DEFAULT_APP_NAME
    database_url: str | None = None
    manage_runtime: bool = True
    application_version: str | None = None
    executor_id: str | None = None
    log_level: str | None = None
    enable_otlp: bool | None = None
    otlp_traces_endpoints: tuple[str, ...] | None = None
    verbose: bool = False
    authorizer: Callable[[str, str, str | None, dict[str, Any] | None], bool] | None = (
        None
    )


@dataclass
class _Runtime:
    config: RuntimeConfig = field(default_factory=RuntimeConfig)
    launched: bool = False
    adopted: bool = False
    client_instance: DBOSClient | None = None
    queues: dict[str, dict[str, Any]] = field(default_factory=dict)
    registered_queues: set[str] = field(default_factory=set)
    lock: threading.RLock = field(default_factory=threading.RLock)
    serializer: Serializer = field(default_factory=CloudpickleSerializer)

    def configure(
        self,
        *,
        name: str | None = None,
        database_url: str | None = None,
        manage_runtime: bool | None = None,
        application_version: str | None = None,
        executor_id: str | None = None,
        log_level: str | None = None,
        enable_otlp: bool | None = None,
        otlp_traces_endpoints: Sequence[str] | None = None,
        verbose: bool | None = None,
        authorizer: (
            Callable[[str, str, str | None, dict[str, Any] | None], bool] | None
        ) = None,
    ) -> None:
        """Set the runtime configuration before the first execution."""
        incoming = RuntimeConfig(
            name=name or self.config.name,
            database_url=(
                database_url if database_url is not None else self.config.database_url
            ),
            manage_runtime=(
                manage_runtime
                if manage_runtime is not None
                else self.config.manage_runtime
            ),
            application_version=(
                application_version
                if application_version is not None
                else self.config.application_version
            ),
            executor_id=(
                executor_id if executor_id is not None else self.config.executor_id
            ),
            log_level=log_level or self.config.log_level,
            enable_otlp=(
                enable_otlp if enable_otlp is not None else self.config.enable_otlp
            ),
            otlp_traces_endpoints=(
                tuple(otlp_traces_endpoints)
                if otlp_traces_endpoints is not None
                else self.config.otlp_traces_endpoints
            ),
            verbose=verbose if verbose is not None else self.config.verbose,
            authorizer=(
                authorizer if authorizer is not None else self.config.authorizer
            ),
        )
        live = _live_instance()
        if (
            live is not None
            and incoming.database_url is not None
            and incoming.database_url
            != (getattr(live, "_config", {}) or {}).get("system_database_url")
        ):
            raise DurableError(
                "Durable.configure(database_url=...) conflicts with the DBOS "
                "instance already created in this process. DBOS owns that "
                "setting; omit database_url to adopt the live runtime."
            )
        with self.lock:
            if (
                self.launched
                and replace(incoming, verbose=self.config.verbose) != self.config
            ):
                raise DurableError(
                    "Durable.configure() cannot change configuration after the "
                    "runtime has launched. Configure once at startup."
                )
            self.config = incoming
            self._apply_verbosity(incoming.verbose)

    def set_verbose(self, verbose: bool) -> None:
        """Toggle DBOS and DSPy log verbosity for this process."""
        with self.lock:
            self.config = replace(self.config, verbose=verbose)
            self._apply_verbosity(verbose, force=True)

    def _apply_verbosity(self, verbose: bool, *, force: bool = False) -> None:
        explicit = self.config.log_level
        # A live instance belongs to the host application; do not mute its
        # logging unless the caller asked for an explicit level.
        if force or _live_instance() is None or explicit is not None or verbose:
            logging.getLogger("dbos").setLevel(
                explicit or ("INFO" if verbose else "WARNING")
            )
        # DSPy's direct-forward warning is noise when Durable instruments a
        # module; hide it unless the caller asked for verbose output.
        logging.getLogger("dspy.primitives.module").setLevel(
            logging.WARNING if verbose else logging.ERROR
        )

    @property
    def name(self) -> str:
        live = _live_instance()
        if live is not None:
            configured = (getattr(live, "_config", {}) or {}).get("name")
            if configured:
                return str(configured)
        return self.config.name

    def resolve_database_url(self) -> str:
        """Return the system database URL DBOS will use."""
        live = _live_instance()
        if live is not None:
            configured = (getattr(live, "_config", {}) or {}).get("system_database_url")
            if configured:
                return str(configured)
        if self.config.database_url:
            return self.config.database_url
        # DBOS defaults to sqlite:///{name-with-underscores}.sqlite. Ask its
        # config processor rather than duplicating the naming rule.
        from dbos._dbos_config import process_config

        resolved = process_config(data={"name": self.config.name})
        return str(resolved["system_database_url"])

    def ensure_launched(self) -> None:
        """Launch DBOS on first use, or adopt the existing process instance."""
        load_dbos()
        with self.lock:
            if self.launched:
                self._sync_queues()
                return
            live = _live_instance()
            if not self.config.manage_runtime:
                if live is None:
                    raise DurableError(
                        "Durable.configure(manage_runtime=False) requires an "
                        "existing DBOS instance; construct and launch DBOS "
                        "first, or leave manage_runtime=True."
                    )
                if not getattr(live, "_launched", False):
                    raise DurableError(
                        "Durable.configure(manage_runtime=False) requires the "
                        "existing DBOS instance to be launched before durable "
                        "work starts."
                    )
                self._adopt(live)
                return
            self._launch()

    def launch(self) -> None:
        """Explicitly launch DBOS, or adopt an existing process instance."""
        load_dbos()
        with self.lock:
            if self.launched:
                self._sync_queues()
                return
            live = _live_instance()
            if not self.config.manage_runtime:
                if live is None or not getattr(live, "_launched", False):
                    raise DurableError(
                        "Durable.configure(manage_runtime=False) requires an "
                        "existing launched DBOS instance."
                    )
                self._adopt(live)
                return
            self._launch()

    def _adopt(self, live: DBOS) -> None:
        """Use an existing DBOS instance instead of owning one."""
        live_config = getattr(live, "_config", {}) or {}
        live_url = live_config.get("system_database_url")
        if (
            self.config.database_url is not None
            and live_url is not None
            and str(live_url) != self.config.database_url
        ):
            raise DurableError(
                "DBOS is already configured with system_database_url="
                f"{str(live_url)!r}; Durable.configure(database_url="
                f"{self.config.database_url!r}) conflicts with it. Omit "
                "database_url so Durable adopts the live runtime."
            )
        if not self.adopted:
            self.adopted = True
            # A client created before adoption points at the wrong database.
            if self.client_instance is not None:
                try:
                    self.client_instance.destroy()
                finally:
                    self.client_instance = None
        self.launched = True
        if not getattr(live, "_launched", False):
            load_dbos().DBOS.launch()
        self._register_pending_queues(load_dbos().DBOS)

    def _register_pending_queues(self, dbos: type[DBOS]) -> None:
        for queue_name, options in self.queues.items():
            if queue_name in self.registered_queues:
                continue
            dbos.register_queue(queue_name, **options)
            self.registered_queues.add(queue_name)

    def _sync_queues(self) -> None:
        """Register declared queues on the live DBOS instance."""
        live = _live_instance()
        if live is None or not getattr(live, "_launched", False):
            return
        if not any(
            queue_name not in self.registered_queues for queue_name in self.queues
        ):
            return
        self._register_pending_queues(load_dbos().DBOS)

    def ensure_instance(self) -> None:
        """Construct DBOS from the Durable config without launching it."""
        load_dbos()
        with self.lock:
            if _live_instance() is not None:
                return
            if not self.config.manage_runtime:
                raise DurableError(
                    "Durable.configure(manage_runtime=False) requires an "
                    "existing DBOS instance; construct it first, or leave "
                    "manage_runtime=True."
                )
            from dbos import DBOS, DBOSConfig

            config: DBOSConfig = {"name": self.config.name}
            if self.config.database_url:
                config["system_database_url"] = self.config.database_url
            if self.config.application_version:
                config["application_version"] = self.config.application_version
            if self.config.executor_id:
                config["executor_id"] = self.config.executor_id
            if self.config.log_level:
                config["log_level"] = self.config.log_level
                config["console_log_level"] = self.config.log_level
            elif not self.config.verbose:
                config["log_level"] = "WARNING"
                config["console_log_level"] = "WARNING"
            config["serializer"] = self.serializer
            self._apply_verbosity(self.config.verbose)
            DBOS(config=config)
            enable_otlp = self.config.enable_otlp
            if enable_otlp is None:
                enable_otlp = _otel_tracer_provider_configured() or bool(
                    self.config.otlp_traces_endpoints
                )
            if enable_otlp:
                DBOS.tracer.config(
                    {
                        "name": self.config.name,
                        "telemetry": {
                            "disable_otlp": False,
                            "OTLPExporter": {
                                "tracesEndpoint": list(
                                    self.config.otlp_traces_endpoints or ()
                                )
                            },
                        },
                    }
                )

    def _launch(self) -> None:
        live = _live_instance()
        if live is not None:
            self._adopt(live)
            return
        self.ensure_instance()
        from dbos import DBOS

        DBOS.launch()
        self.launched = True
        self._register_pending_queues(DBOS)

    def register_queue(self, name: str, **options: Any) -> None:
        """Declare a persistent queue before workers launch."""
        with self.lock:
            existing = self.queues.get(name)
            if existing is not None:
                if options and options != existing:
                    raise DurableError(
                        f"queue {name!r} was already declared with different options"
                    )
                return
            self.queues[name] = options
            live = _live_instance()
            if live is not None and getattr(live, "_launched", False):
                load_dbos().DBOS.register_queue(name, **options)
                self.registered_queues.add(name)

    def client(self) -> DBOSClient:
        """Return a DBOS client for control-plane operations."""
        load_dbos()
        with self.lock:
            if self.client_instance is None:
                from dbos import DBOSClient

                live = _live_instance()
                live_config = getattr(live, "_config", {}) or {}
                options: dict[str, Any] = {}
                schema = live_config.get("dbos_system_schema")
                if schema:
                    options["dbos_system_schema"] = schema
                self.client_instance = DBOSClient(
                    system_database_url=self.resolve_database_url(),
                    application_name=self.name,
                    serializer=(getattr(live, "_serializer", None) or self.serializer),
                    **options,
                )
            return self.client_instance

    def destroy(
        self,
        *,
        destroy_registry: bool = False,
        workflow_completion_timeout_sec: int = 0,
    ) -> None:
        """Destroy the DBOS runtime, matching ``DBOS.destroy``."""
        with self.lock:
            if self.client_instance is not None:
                try:
                    self.client_instance.destroy()
                finally:
                    self.client_instance = None
            live = _live_instance()
            if live is not None or destroy_registry:
                load_dbos().DBOS.destroy(
                    destroy_registry=destroy_registry,
                    workflow_completion_timeout_sec=workflow_completion_timeout_sec,
                )
            self.launched = False
            self.adopted = False
            self.registered_queues.clear()

    def shutdown(self, *, timeout: float = 10.0) -> None:
        """Stop DBOS and release the client. Safe to call repeatedly.

        An adopted runtime belongs to the host application and is left
        running; only the client and Durable state are released. ``timeout``
        is how long to let active workflows finish before an owned executor is
        torn down.
        """
        with self.lock:
            if self.client_instance is not None:
                try:
                    self.client_instance.destroy()
                finally:
                    self.client_instance = None
            if self.launched and not self.adopted:
                load_dbos().DBOS.destroy(workflow_completion_timeout_sec=int(timeout))
            self.launched = False
            self.adopted = False
            self.registered_queues.clear()


_runtime = _Runtime()


def runtime() -> _Runtime:
    """Return the process-wide durable runtime."""
    return _runtime
