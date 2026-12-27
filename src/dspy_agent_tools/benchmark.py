"""Synthetic routing fixtures. Each record specifies a prompt, argument fragment and reply.

The comparison runner never executes the underlying tools. Labeled fragments
are deliberately simple and are not a test of equivalent shell commands.
"""

from __future__ import annotations

# Prompt, required argument substring, simulated observation / expected answer.
CODING = {
    "read_file": [
        ("What is the release codename in VERSION?", "VERSION", "Cobalt"),
        (
            "Read docs/owner.txt and give me the maintainer's name.",
            "owner.txt",
            "Meera",
        ),
        ("What port is configured in server.toml?", "server.toml", "8172"),
        ("Which license is declared in LICENSE?", "LICENSE", "Apache-2.0"),
        (
            "Open .python-version and report the exact version.",
            ".python-version",
            "3.13.6",
        ),
        ("Tell me the title at the top of README.md.", "README.md", "Juniper"),
        ("Read the contents of tmp/last_build.", "last_build", "build-206"),
        ("Which timezone does config/app.ini specify?", "app.ini", "Europe/Oslo"),
        ("What is the first word in notes.txt?", "notes.txt", "Alpine"),
    ],
    "bash_ripgrep": [
        ("Which file defines normalize_price?", "normalize_price", "src/pricing.py"),
        (
            "Where does the string OUT_OF_STOCK occur in the code?",
            "OUT_OF_STOCK",
            "cart/errors.ts",
        ),
        ("Locate all references to CachePolicy in src.", "CachePolicy", "src/store.go"),
        (
            "Find the path of the test that mentions sample_widget.",
            "sample_widget",
            "tests/test_basic.py",
        ),
        (
            "Which source contains the literal deprecated_route?",
            "deprecated_route",
            "router.rs",
        ),
        (
            "In which file do we import metrics_client?",
            "metrics_client",
            "worker/init.py",
        ),
        (
            "Search the text in docs for the phrase winter plan. Return the matching path.",
            "winter plan",
            "docs/roadmap.md",
        ),
        ("Which file calls computeTotal?", "computeTotal", "ui/invoice.ts"),
        ("Find the location of the FIXME comment in lib.", "FIXME", "lib/parser.c"),
    ],
    "bash_find": [
        (
            "Find the directory named fixtures anywhere under tests using a filename regex.",
            "fixtures",
            "tests/unit/fixtures",
        ),
        (
            "Locate filenames beginning with report by regex.",
            "report",
            "out/report57.csv",
        ),
        (
            "Where is the file named Dockerfile? Match by name recursively.",
            "Dockerfile",
            "ops/Dockerfile",
        ),
        ("Find directories matching the regex ^vendor$.", "vendor", "lib/vendor"),
        (
            "Walk the project for filenames containing changelog using a case-insensitive regex.",
            "changelog",
            "docs/Changelog.md",
        ),
        (
            "Search for paths named Makefile with a filename regular expression.",
            "Makefile",
            "native/Makefile",
        ),
        ("Locate directories starting with shard by name.", "shard", "data/shard07"),
        (
            "Find filenames matching the regular expression ^task[0-9]+.",
            "task",
            "tasks/task12.yml",
        ),
        (
            "Use a name regex to locate a file called lockfile.",
            "lockfile",
            "packages/demo/lockfile",
        ),
    ],
    "bash_glob": [
        ("Which path matches src/**/*.tsx?", "*.tsx", "src/views/Home.tsx"),
        ("Expand the glob docs/*.rst.", "*.rst", "docs/index.rst"),
        (
            "Return the paths matching **/migrations/*.sql.",
            "*.sql",
            "db/migrations/002.sql",
        ),
        (
            "What matches the wildcard assets/icon-*.svg?",
            "icon-",
            "assets/icon-play.svg",
        ),
        (
            "List matches for the pattern tests/test_*.py.",
            "test_",
            "tests/test_order.py",
        ),
        ("Find files with the glob logs/202?-*.txt.", "202?", "logs/2025-03.txt"),
        (
            "Use the glob packages/*/package.json and report the match.",
            "package.json",
            "packages/map/package.json",
        ),
        ("Resolve the wildcard build/**/*.whl.", "*.whl", "build/dist/map-2.whl"),
        ("Show files matching examples/*.ipynb.", "*.ipynb", "examples/start.ipynb"),
    ],
    "bash_ls": [
        ("List the immediate contents of src.", "src", "entry.py"),
        ("What is directly inside the assets folder?", "assets", "banner.svg"),
        ("Show a long directory listing of dist.", "dist", "planner.whl"),
        ("Which entries are in the top level of config?", "config", "staging.ini"),
        (
            "Show hidden entries in the directory cache without recursion.",
            "cache",
            ".stamp",
        ),
        ("List the children of examples one level deep.", "examples", "basic.py"),
        (
            "Which items are in the root of tests? Don't descend.",
            "tests",
            "conftest.py",
        ),
        ("Display directory entries directly under scripts.", "scripts", "prepare.sh"),
        ("Show what's in the output folder, one level only.", "output", "totals.csv"),
    ],
    "bash_exec": [
        ("Print the current Git branch using git.", "git", "feature/june"),
        ("Run pytest -q and tell me how many tests passed.", "pytest", "37 passed"),
        ("Run python --version. What version is installed?", "python", "3.13.12"),
        ("What does git status --short report?", "git", "M plan.txt"),
        ("Run npm test and report the result.", "npm", "62 passed"),
        ("Get the short Git commit hash via the terminal.", "git", "9bdc407"),
        ("Run uname -m and report the architecture.", "uname", "aarch64"),
        ("Run the make check target. What does it print?", "make", "Checks passed"),
        ("Check the installed uv version from the command line.", "uv", "0.12.16"),
    ],
    "write_file": [
        (
            "Create a new hello.txt containing Hello. Return the new snapshot.",
            "hello.txt",
            "08ae120c",
        ),
        (
            "Save the text blue to a new color.txt. Return the snapshot.",
            "color.txt",
            "0f5bfa07",
        ),
        ("Create an empty .keep file. Return its snapshot.", ".keep", "def453cb"),
        (
            "Write a new config.json containing {}. Provide its snapshot.",
            "config.json",
            "dd212a17",
        ),
        (
            "Create a new file VERSION with 2.0 and report its snapshot.",
            "VERSION",
            "e8420ce3",
        ),
        (
            "Create a fresh log.md containing # Log and give the resulting snapshot.",
            "log.md",
            "b8417e92",
        ),
        (
            "Save an empty JSON array in a new rows.json and report the snapshot.",
            "rows.json",
            "a6f4c92e",
        ),
        (
            "Create task.txt with the text pending. What snapshot is returned?",
            "task.txt",
            "01aac3c0",
        ),
        (
            "Create a new key.csv with header id,name and return the snapshot.",
            "key.csv",
            "5804fc03",
        ),
    ],
    "edit_file": [
        (
            "In a.ini snapshot 1133ccaa replace slow with fast. Return the new snapshot.",
            "a.ini",
            "b0dd4513",
        ),
        (
            "Replace line 3 in b.md with Welcome using snapshot a1234567. Return the new snapshot.",
            "b.md",
            "1356cdee",
        ),
        (
            "For c.py snapshot cdef1212 change MAX=1 to MAX=3. Report the new snapshot.",
            "c.py",
            "7bea1365",
        ),
        (
            "Delete lines 6-8 in d.txt using snapshot 10002000. Return the new snapshot.",
            "d.txt",
            "8dbfba81",
        ),
        (
            "Rename the single word rose to lily in e.csv snapshot abcdabcd. Return the new snapshot.",
            "e.csv",
            "36922faa",
        ),
        (
            "In f.ts snapshot 4f4f1111 replace line 1 with // start. Report the new snapshot.",
            "f.ts",
            "f1bcc448",
        ),
        (
            "In g.html snapshot 3210abcf replace Home with Index. Return the updated snapshot.",
            "g.html",
            "017dfa4b",
        ),
        (
            "Remove line 2 of h.cfg snapshot 0011aabb. Report the new snapshot.",
            "h.cfg",
            "69c229ab",
        ),
        (
            "Change dev to prod in i.env snapshot 0102beef. Return the new snapshot.",
            "i.env",
            "28ea19cc",
        ),
    ],
    "delete_file": [
        ("Delete old.tmp. Report the removed path.", "old.tmp", "old.tmp"),
        (
            "Remove the file output/stale.csv. Return the deleted path.",
            "stale.csv",
            "output/stale.csv",
        ),
        ("Unlink cache.pid and confirm its name.", "cache.pid", "cache.pid"),
        (
            "Delete the obsolete file NOTES.bak and identify what was deleted.",
            "NOTES.bak",
            "NOTES.bak",
        ),
        (
            "Remove the file temp/data.bin and report the removed path.",
            "data.bin",
            "temp/data.bin",
        ),
        (
            "Delete unused.log only if the snapshot is 1042feab. Give its name.",
            "unused.log",
            "unused.log",
        ),
        (
            "Remove the symlink alias.txt. Confirm the deleted path.",
            "alias.txt",
            "alias.txt",
        ),
        ("Delete build/old.zip and give the filename.", "old.zip", "old.zip"),
        ("Unlink the file run.lock. Report its name.", "run.lock", "run.lock"),
    ],
    "bash_ripgrep_batch": [
        (
            "Search file contents separately for TODO and FIXME in one batch. Which file matches both?",
            "FIXME",
            "src/plan.rs",
        ),
        (
            "Batch two independent code searches for load_item and save_item. Give the common path.",
            "load_item",
            "lib/items.py",
        ),
        (
            "In one batch search docs separately for alpha and beta. Which page has both?",
            "alpha",
            "docs/terms.md",
        ),
        (
            "Run separate content searches for Mutex and Atomic in one call. Name the common file.",
            "Mutex",
            "src/sync.go",
        ),
        (
            "Look for user_id and team_id in file contents with two labeled searches in one call. Give the shared file.",
            "team_id",
            "db/link.sql",
        ),
        (
            "Batch text searches for redFlag and greenFlag. Return the common path.",
            "redFlag",
            "flags.ts",
        ),
        (
            "Search source for old_api and new_api separately in one call. Report the common file.",
            "new_api",
            "compat.py",
        ),
        (
            "Batch two text lookups, retryCount and maxDelay. Which file matches both?",
            "maxDelay",
            "lib/retry.ts",
        ),
        (
            "Search contents for assertEqual and assertTrue separately in one batch. Name the common file.",
            "assertTrue",
            "test_core.py",
        ),
    ],
    "": [
        ("What is 6 times 7? Answer with digits.", "", "42"),
        ("Uppercase the word violet.", "", "VIOLET"),
        ("What is the final path component of docs/intro.md?", "", "intro.md"),
        ("How many items are in [3, 4, 5]? Answer with a digit.", "", "3"),
        ("Given x = 4, what is x + 8? Answer with digits.", "", "12"),
        ("Spell cat backwards.", "", "tac"),
        ("What extension does image.png have?", "", "png"),
        ("Return the literal word READY.", "", "READY"),
        ("What Boolean value is the opposite of false?", "", "true"),
        ("Join the strings sun and rise without spaces.", "", "sunrise"),
    ],
}
