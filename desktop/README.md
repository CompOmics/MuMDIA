# MuMDIA Console

Desktop interface for the MuMDIA search engine, for people who should not have to use
a terminal. Windows and Linux.

This directory is a **separate Cargo workspace**. It is not a member of
`rust/mumdia`'s workspace and does not depend on the `mumdia` crate, so
`cargo test --workspace` in the engine never compiles a webview.

## Running it during development

```bash
cd desktop/src-tauri
cargo run
```

The application needs an engine binary. It looks in this order:

1. `$MUMDIA_BIN`, if set;
2. beside its own executable, and in a `binaries/` subdirectory beside it (this is
   where a release bundle puts it);
3. `rust/mumdia/target/release/mumdia` relative to a `cargo run` build, which is the
   convenient case while developing;
4. anything named `mumdia` on `PATH`.

It runs `--version` on whatever it finds at startup, so a binary that exists but
cannot execute fails immediately rather than an hour into a search.

To point it at a specific build:

```bash
MUMDIA_BIN=/path/to/mumdia cargo run          # Linux
$env:MUMDIA_BIN = "C:\path\to\mumdia.exe"; cargo run   # Windows PowerShell
```

## Why the engine is a subprocess and not a linked library

The engine is a library crate, so linking it looks attractive. It is the wrong
choice, for one decisive reason: **the engine installs no signal handler anywhere**,
so stopping a run is a kill, and a Rust thread cannot be killed. Linked in-process
there would be no Stop button at all.

Two supporting reasons. A stage panic would take the whole application down rather
than ending one run — and the engine does still panic on some malformed input. And
rayon's global pool can only be built once per process, so `--threads` could not
change between runs.

The cost is that the application must resolve a path and manage a process tree. That
is `src/engine.rs` and `src/run.rs`.

## Process control

The tree is three deep: application, engine, and the Python workers the engine
spawns. Killing only the engine orphans a worker that may hold tens of gigabytes.

- **Linux**: the engine is spawned into a new process group, and cancelling signals
  the group (`TERM`, then `KILL`).
- **Windows**: `taskkill /T /F` walks the tree at kill time.

A hard kill skips destructors, so the engine's atomic-write layer never removes its
`.tmp-<pid>` files. Cancelling therefore sweeps them from the output directory, or the
next run would start in a dirty folder.

Closing the window cancels every running search, for the same reason.

The terminal state is published in one place. `cancel` records the intent and kills
the tree; the thread that reaps the engine reads that intent and publishes `cancelled`,
`done` (the engine finished before the kill landed, so its outputs are complete) or
`failed`. Until then the status stays `running` with `cancel_requested` set and the
interface shows "Stopping". Two writers used to race here, and a stopped run could be
shown as failed with the last log line as its error (docs/29 #14).

## Output ownership

Two engines writing one results folder interleave their artifacts with no error from
either. A run reserves its results folder before the engine is spawned, by canonical
path so that spellings and, on Windows, case name one folder, and releases it when its
end is published; a second Start into an active folder is refused with the owning run
named. The frontend also refuses to start while a Start is in progress or while the run
it follows is still running, because it can show and stop only one (docs/29 #5).

## How progress works

No log parsing. Every engine stage writes `<artifact>.report.json` beside its output,
carrying the producing stage, row count, elapsed time and per-stage statistics. The
application polls the output directory and folds those into one row per stage.

The results panel is read from `psms_scored.parquet.report.json`, which records the
classifier that **actually** ran alongside the one requested. Those differ when a
sidecar fails and `rescore.strict` is false, and the interface says so rather than
echoing the request.

## Frontend

Plain ES modules, no framework and no build step, so the release pipeline needs no
Node. `ui/` is served as static files alongside the generated schema-driven Settings
editor (`configs/config-schema.json`).

## Analysis components

The application installs its own Python environment with `uv`, so conda is never
needed. By default it goes under the per-user data directory (`%LOCALAPPDATA%\MuMDIA` or
`~/.local/share/MuMDIA`), not beside the executable, because on Windows that is
Program Files and an installer that needs administrator rights on first run is not
an easy install. On Windows, an administrator can choose the program folder instead,
shared by every user ("Where the components are installed" below).

**Searching without the components is refused.** MuMDIA does run with no Python at
all, but the recorded numbers make that a bad default to offer: on the same file the
fully native FASTA path returns about 1,213 report rows against about 10,300 for the
imported-library workflow with DeepLC and neural rescoring. The refusal predicate is
narrow on purpose -- "this configuration requires no sidecar at all", asked of
`mumdia doctor --json` rather than kept as a list here. Refusing anything mentioning
`native_tda` would be wrong: on an imported library it measured 10,847 against
`nn_torch`'s 10,914.

**Installed is tested by importing, not by finding.** The routine status check asks
`importlib.util.find_spec`, which is cheap enough to run on every refresh because it
only locates a package; it never loads a native library. That let an environment whose
torch could not initialise its DLLs (a Windows machine without a current Microsoft
Visual C++ runtime) show every component green, and the first search stopped two
minutes in with `OSError: [WinError 1114] ... torch\lib\c10.dll`. So `loadcheck`
imports the packages for real, in a subprocess bounded at 120 s, `deeplc` first as the
workers do and with one torch operation: when an installation finishes, and the first
time a session finds an environment already installed (in the background; the card
reads "testing..." meanwhile and a search waits for it). An environment that fails is
marked "cannot load", the installation log shows the end of the traceback, the banner
says what to do (for a torch DLL failure: install the runtime from
https://aka.ms/vs/17/release/vc_redist.x64.exe, reboot, check for an older
`msvcp140.dll` on `PATH` with `where msvcp140.dll`), and **Re-check** runs the import
again. The result is kept for the session and per set of package versions, so an
upgrade is tested again. The application's own `doctor` calls, which ask only which
roles a configuration needs and which converters exist, set
`MUMDIA_DOCTOR_IMPORT_CHECK=0` so they do not repeat that import.

### The Visual C++ runtime

PyTorch's Windows wheels need the Microsoft Visual C++ 2015-2022 x64 runtime
(`vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll`) at 14.40 or newer, and a
fresh Windows does not always have one; without it the real import above fails on
`torch\lib\c10.dll`. Two things provide it.

**The installer carries it.** The release MSI merges Microsoft's merge module for the
runtime (`Microsoft_VC14x_CRT_x64.msm`) from the Visual Studio installation on the
build runner (`src-tauri/wix/vc-runtime.wxs`, added by `tauri.vcruntime.conf.json`).
Installing MuMDIA therefore installs the runtime into `System32` with Windows
Installer's own rules: no network at install time, and a file is never replaced by an
older one, so a machine that already has a newer runtime keeps it and the
installation succeeds. The runtime files are shared, reference-counted components:
uninstalling MuMDIA leaves them for the other programs that installed them too. The
options considered, and why this one:

- **the merge module (chosen)**: native to the MSI that Tauri already builds, works
  offline, and needs no custom action. Microsoft describes merge modules for the
  runtime as deprecated in favour of the redistributable installer, but still ships
  and supports them; the cost of the choice is that a runtime installed this way is
  updated by installing a newer MuMDIA or the redistributable, not on its own;
- **running `vc_redist.x64.exe` from a custom action**: it is itself a Windows
  Installer package, and Windows Installer runs one installation at a time, so
  launched from inside the MSI's own installation it fails with 1618 ("another
  installation is in progress") unless it is scheduled after the installation has
  finished, outside its transaction and its elevation. It also adds 25 MB that must be pinned and
  re-pinned;
- **an NSIS bundle**: Tauri can build one and run the redistributable from it, but
  it would replace the MSI, which existing installations upgrade from, and give up
  the administrative install the release workflow inspects.

`release.yml` locates the module with `ci/find_vc_merge_module.ps1`, checks it before
the build and the built MSI after it with `ci/check_msi_runtime.ps1` (the merge module
recorded in `ModuleSignature`, the three DLLs in the `File` table at 14.40 or newer,
installed into `System64Folder`), and the Windows CI job also installs the MSI on a
runner that already has a newer runtime and uninstalls it again. A plain
`cargo tauri build` does not read the overlay and produces an MSI without the
runtime, which is the right default on a developer machine without Visual Studio's
merge modules.

The runtime is redistributed under the Microsoft Visual Studio license terms, which
allow the files on Visual Studio's redistribution list (REDIST.TXT), the runtime's
merge modules among them, to be distributed as part of an application. It is not a
Rust dependency, so it is not in `THIRD_PARTY_LICENSES.md` or `sbom.cdx.json`, both
of which describe the engine binary; in Windows' list of installed programs it is
part of MuMDIA rather than an entry of its own.

**The Components screen installs it on request.** For a machine where the installer
did not provide it (an installation from an older MSI, or a runtime removed
afterwards), a failed real import whose traceback is a torch DLL failure shows
**Install Visual C++ runtime** next to Re-check, on Windows only. Nothing happens until it is pressed.
Then `vcruntime.rs`:

1. downloads https://aka.ms/vs/17/release/vc_redist.x64.exe, Microsoft's permanent
   link to the current redistributable, into a new directory under `%TEMP%`, with
   progress (a proxy is read from `HTTPS_PROXY` / `ALL_PROXY`; a failed download says
   so and gives the link to install it by hand);
2. holds the file open so that it can be read but not replaced, and asks Windows for
   its Authenticode signature (`Get-AuthenticodeSignature`, with the path passed in
   an environment variable, never in the script). Anything but a valid signature
   whose signer's organisation is `Microsoft Corporation` is refused and the file
   deleted;
3. launches it elevated with `/install /passive /norestart`: Windows shows its
   permission prompt, and declining it is reported as such. The installer's own
   window shows its progress;
4. reads the exit code: 0 installed; 1638, this or a newer runtime was already there,
   so the failure is more likely an older `msvcp140.dll` earlier on `PATH`
   (`where msvcp140.dll` lists them in the order Windows tries them); 3010, installed
   but Windows must restart first, which the screen says; 1602 closed, 1618 another
   installation running, anything else with the code and the manual link;
5. after 0, 1638 or 3010, tests every environment whose import failed again, as
   Re-check does, so the cards move to "testing..." and then to the new result.

The sequence is a small state machine over three steps behind a trait, so it and
every message are unit-tested without Windows; the Windows CI job runs the real
signature check on system binaries, the hold, and the whole sequence against
Microsoft's server on the runner (which takes the 1638 path). Not tested anywhere: a
real Windows machine without the runtime, and the permission prompt itself, which
the hosted runners do not show.

### Uninstalling does not remove them

An MSI removes exactly what it placed under Program Files. Everything the
application downloads or builds is written at runtime under the data directory, so
an uninstall leaves all of it behind: two Python environments, ThermoRawFileParser,
an optionally downloaded DIA-NN, the predicted-library cache and the saved settings.
Measured on one development machine, 8.9 GB of it, with nothing in the interface
that could remove it.

That the installer leaves it is not itself the bug, and the fix is deliberately not
a WiX uninstall custom action:

- an upgrade reinstalls over the same data directory and reuses a
  several-hundred-megabyte download and a library cache that costs hours to rebuild;
- an MSI "uninstall" also runs during some upgrade paths, so a silent delete there
  would destroy a predicted library as a side effect of a version change.

The Setup screen therefore has a **Managed data** card. `components::inventory`
lists what exists, item by item, with the bytes each occupies; each row names the
exact paths and takes two clicks to remove. The items are `primary`, `ms2pip`,
`thermo`, `diann`, `libraries` and `settings`, and each directory name comes from a
constant exported by the module that writes there, so a rename cannot leave
something behind that nothing offers to remove.

One more row, `engine_caches` ("Search caches"), is not the application's own: it is
the engine's cache of FASTA-built libraries and DeepLC projections (docs/14, "The
engine's caches"), which the engine keeps within `MUMDIA_CACHE_MAX_GB` (100 GB by
default). On Windows it lives in `%LOCALAPPDATA%\MuMDIA\cache`, inside the data
directory; on Linux and macOS in `~/.cache/mumdia` or `~/Library/Caches/mumdia`, outside
it. Only the engine knows which names in that directory are its own, so the row is listed
through `mumdia cache --json` and removed through `mumdia cache clear --json`, not through
`remove_in`; an engine without the command offers no row.

Two properties matter and are tested. `remove_in` resolves the real parent directory
and refuses anything outside the data directory, and refuses a symbolic link
outright, because this is a recursive delete driven by a string from the frontend.
`components_remove` refuses entirely while a search, an installation or a library
build is running, since those hold the very files it would delete.

When an administrator chose the program folder for the components, the same holds for
`<installation folder>\components`: the installer did not place it, so uninstalling leaves
it ("Where the components are installed" below).

By hand, the same thing:

```powershell
Remove-Item -Recurse -Force "$env:LOCALAPPDATA\MuMDIA"           # everything
Remove-Item -Recurse -Force "$env:LOCALAPPDATA\MuMDIA\python"    # just the environment
mumdia cache clear                                               # just the search caches
```

```bash
rm -rf ~/.local/share/MuMDIA
mumdia cache clear      # the search caches, in ~/.cache/mumdia
```

### Storage folder

Before the Storage folder existed, everything above lived in fixed per-user places on the
system drive: the data directory (`%LOCALAPPDATA%\MuMDIA`, `~/.local/share/MuMDIA`), the
engine's caches, the system's temporary folder, the predictors' model downloads in the home
folder, and `uv`'s package cache. On an account whose profile is small, roams, is synced or
may not be written, a search failed in whichever came first, and nothing on the screen
could move it.

The Setup screen's **Storage folder** card shows the folder in use, its free space and
whether it can be written (a file created and renamed there, which is what the caches and
installers do), with **Change...** (a folder picker) and **Use the default**. A picked
folder that is not new, not empty and not already a storage folder (marked by
`.mumdia-storage`) gets a `MuMDIA` sub-folder, so a user's own `configs` or `libraries`
folder in, say, Documents is never mixed with MuMDIA's or offered for removal on the
Managed data card. The storage folder holds:

| sub-folder | what | exported to the engine and `uv` as |
|---|---|---|
| `libraries/`, `configs/` | predicted DIA-NN libraries, saved settings | (the application's own) |
| `cache/` | the engine's caches | `MUMDIA_CACHE_DIR` |
| `temp/` | temporary files of the engine, its Python workers and this application (the Visual C++ runtime download) | `MUMDIA_TEMP_DIR` |
| `models/` | MS2PIP and AlphaPeptDeep model downloads | `MUMDIA_MODEL_DIR` |
| `uv-cache/` | `uv`'s package cache | `UV_CACHE_DIR` |

The Python environments and the downloaded tools (ThermoRawFileParser, DIA-NN) stay in the
default folder unless **Also keep the Python environments and downloaded tools there** is
ticked (when they are in the program folder, they stay there and the option is not offered): an environment cannot be relocated (its interpreter paths are absolute), so moving
it means installing it again, a few hundred megabytes nobody should get by surprise. With
the option, `uv`'s interpreters move too (`uv-python/`, `UV_PYTHON_INSTALL_DIR`). Nothing is
copied in either case: the caches, libraries and models are rebuilt or downloaded where the
new folder is, and the old folder's items can be removed from the Managed data card first.

The setting is kept in `storage.json` in the default folder, the one place the application
can find before it knows the setting. `MUMDIA_DATA_DIR`, set before the application starts,
replaces that default folder (environments and `storage.json` included), for an account
whose profile cannot be written at all. A variable exported to the engine never overrides
one already in the application's environment, and nothing is exported while no folder is
chosen, so the engine's own defaults then hold exactly as before. The folder is never a
configuration value, so a configuration's hash and a search's output do not depend on it.

A change is refused while a search, an installation, a library build or the viewer is
running, as a removal is. The search preflight blocks a results folder or a chosen storage
folder that cannot be written (checked without creating the results folder), and warns
about a folder inside OneDrive or on a network share and about a storage folder with less
than 20 GB free. The run log (`mumdia-console.log`) is opened before the engine starts, and
a results folder that cannot take it stops the start with the reason instead of running a
search with no log. The pure logic is `src/storage.rs`, with its tests.

### Where the components are installed

The components are the Python environments and ThermoRawFileParser (DIA-NN's own installer
decides where DIA-NN goes). On Windows, the administrator who runs the MuMDIA installer
chooses where they go:

| | Each user's own folder (default) | The program folder |
|---|---|---|
| folder | `%LOCALAPPDATA%\MuMDIA` (or the storage folder) | `<installation folder>\components`, by default `C:\Program Files\MuMDIA\components` |
| installed by | each user, from the Setup screen, without administrator rights | an administrator, once for every user |
| a standard user | installs, updates and removes their own copy | runs them and cannot change them |

In both modes each user's data stays per-user: libraries, settings, setups, caches, temporary
files, model downloads, results, run logs, and the located DIA-NN with the user's licence
answer. The choice is recorded in `HKLM\Software\CompOmics\MuMDIA`, value `ComponentsScope`
(`user` or `machine`), which the application reads when it starts (`src/scope.rs`). The
AppImage has no installer, so Linux always uses each user's folder.

**Choosing it.** The interactive installer has an "Analysis components" page after the
installation folder. With the program folder selected, its box "Install the required
components when setup finishes" (ticked by default) makes Finish open MuMDIA, which installs
the required environment at once; Windows asks for an administrator's permission. A silent
installation passes the property, then installs the components from an elevated prompt or a
deployment tool running as SYSTEM:

```powershell
msiexec /i MuMDIA_0.19.0_x64_en-US.msi COMPONENTS_SCOPE=machine /qn
$p = Start-Process "C:\Program Files\MuMDIA\mumdia-console.exe" `
       -ArgumentList "--install-components", "primary,thermo" -Wait -PassThru
$p.ExitCode   # 0 done, 1 failed, 2 bad arguments, 3 not run as administrator
```

`COMPONENTS_SCOPE` is `user` (the default) or `machine`, in any case; any other value stops
the installation (1603) before anything is installed. `--install-components` takes
`primary`, `ms2pip`, `visdia`, `thermo` or `all`; `--remove-components` removes them; both
log to `components\logs\`. The packages are downloaded, so the computer needs network access.
These flags belong to the desktop application; the engine is unchanged.

**On the Setup screen** the folder in use is named. In the program folder, Install, Update,
Reinstall and the Managed data card's Remove run that one change in an elevated copy of the
application (`src/elevate.rs`): Windows shows its permission prompt, where a standard user can
enter an administrator's name and password, and a declined prompt is explained with the
command an administrator can run instead. Such changes run one at a time: a second waits for
the first. The packages are then imported for real as the user at the window. Such an
installation keeps uv's interpreter in `components\uv-python` and its package cache in
`components\uv-cache`, copies packages rather than hard-linking them from the cache,
compiles them and the interpreter's
standard library with `python -m compileall` (a module that does not compile is a warning,
not a failure), and resets the permissions of that environment and of `uv-python` to the
program folder's (`icacls /reset`), so every user can read them. It runs with an
administrator's rights and installs what every user runs, so it takes nothing from the
environment of the user who asked for it: `uv` is the one beside the application and never
one on `PATH`, it reads no `UV_*` variable and no `uv` settings file of the user's, the
storage folder chosen on the Setup screen is not used for its cache, Python is started
isolated (`-I`, so `PYTHONPATH` and the user's own packages are ignored), and `icacls` is
taken from the system directory Windows reports and not from `%SystemRoot%`. The package
cache is removed with the interpreter, from the Managed data card, once no environment is
left. A user's own earlier copies are listed on the Managed data card as "no longer
used"; MuMDIA does not fall back to them, because two copies could hold different package
versions, which change results.

**Upgrades** keep the choice: the installer reads the recorded value back, and a value on the
command line wins. An upgrade does not touch the components. When a release pins newer
package versions, the Setup screen shows "update needed" and searches wait until an
administrator presses Update or runs `--install-components` again, which a deployment script
should do after every upgrade.

**Changing it later.** Install again with the other choice (a newer version with the property,
or, for the installed version, uninstall and install again), or set the value as an
administrator:
`reg add HKLM\Software\CompOmics\MuMDIA /v ComponentsScope /t REG_SZ /d user /f /reg:64`.
Nothing is moved, because an environment cannot be relocated: the components are installed
again in the new place, and the old copy is removed from the Managed data card (the program
folder's before switching back to each user's folder, since the card then no longer lists it).

**Uninstalling** removes what the installer placed, the registry value included, and nothing
else. The program folder's components were placed later, by MuMDIA, so they stay: remove them
from the Managed data card before uninstalling, or afterwards as an administrator, when nobody
is searching: `Remove-Item -Recurse -Force "C:\Program Files\MuMDIA\components"`.

Tested: the folders of both modes (`scope.rs`, `storage.rs`, `components.rs`), the Setup
screen in both (`ci/test_desktop_ui.mjs`), the package's tables (`ci/check_msi_scope.ps1`),
and, on the Windows CI runner, silent installations with each value, the remembered choice,
the installed application's helper on the program folder, and an uninstall that leaves the
components. Not tested: the interactive page and its Finish action, the permission prompt,
a standard user's view of the shared components, and an upgrade between two built versions.

### Two environments, not one (historical)

MS2PIP could not share an environment with DeepLC at the versions this project
tested until 2026-09-07:

    deeplc==4.4.0  -> psm-utils>=1.5 -> sqlalchemy>=2
    ms2pip==4.0.0  ->                   sqlalchemy>=1.3,<2

`uv` reported the pair as unsatisfiable, so the primary environment covers
rescoring, DeepLC and match-between-runs, and MS2PIP got its own, installed on
request and needed only for FASTA-mode library building with predicted
intensities. The shipped MS2PIP is now 4.2.0, which resolves next to DeepLC (the
host specification `env/mumdia-deeplc.yml` holds all three), and the FASTA path
was measured with it (`docs/28`, section 22). The application still installs it as
the separate optional component; folding it into the primary environment and
removing the second `Env` is a follow-up, not a requirement.

### visDIA, the results viewer

A third, optional environment (`Env::Visdia`, `python-visdia`) holds
[visDIA](https://github.com/CompOmics/visDIA) (`mumdia-viewer`), the interactive viewer
for MuMDIA results. Its own environment because its Dash and DuckDB stack has nothing to
do with the analysis packages, and neither should constrain the other.
`env/console-visdia-requirements.txt` pins one visDIA commit through GitHub's source
archive, so no git is needed and everyone on a release gets the same viewer. The file's
comment says what the pinned commit adds and the check on real outputs it was moved with
(at f06aad6: a 12-run diaPASEF second-pass experiment, and the smoke fixture with
`quant.fragment_detail`; at e2010e3: the identification tables of 8.5M- and 31.2M-row
results). About 350 MB on Windows.

The viewer sizes DuckDB's memory limit to the machine, a quarter of physical memory
between 1 and 16 GiB, and prints it at start. To set it, the application would pass
`MUMDIA_VIEWER_MEMORY_LIMIT` in the environment rather than `--memory-limit`: an older
installed viewer rejects a flag it does not know, which is also why the engine goes to it
as `MUMDIA_BIN` rather than `--engine`.

The precursor page's mobilogram card (diaPASEF runs) draws the centroids of the run's own
spectra tables. Under the engine's default retention tier those tables keep the peaks of
the apex scans only (and no MS1 peaks), so the card and the spectrum views show the apex
scan of each scored row at `run_psm_q` of 5% or better and nothing for other scans; a search made with
`output.retain` set to `viewer` (Settings screen, "Files kept after a search") keeps every scan. Its raw-event source runs `mumdia mobilogram`, which the viewer finds
through `--engine` or `MUMDIA_BIN` and which needs the run's `.d` on disk. Without an
engine that has the subcommand, or without the `.d`, the card shows the centroids and
says why the raw source is unavailable.

The Quant QC page's "CVs of your peptides" card (#374) takes a pasted or typed list:
plain sequences (every peptidoform of the sequence), peptidoforms with their modifications,
either with `/2` for one charge, protein accessions or entry names (every precursor of their
groups), and `*`/`?` wildcards. Per condition it shows each matched precursor's CV with the
number of runs that had a value, the list's median CV next to every precursor's, and the entries
that matched nothing as not identified. It reuses the page's CVs: the same quantity (MaxLFQ by
default, per-run quant on the toolbar), conditions, keys and rule. The conditions start from
the ones given on the Search screen, which the manifest records.

"Open in visDIA" sits on the Results screen, on each History entry with a scored table,
and on each file of a separate-files batch. `viewer::open` starts
`python -m mumdia_viewer <dir> --no-browser` from that environment, reads the
`serving ... at http://127.0.0.1:<port>/<token>/` line (with `PYTHONUNBUFFERED`, or a
piped stdout holds it back), and opens only such a loopback address. One viewer per
folder: opening the same folder again shows the running one. A viewer that exits before
it serves is reported with its own last lines, which name the actual problem. Viewers
have no window of their own, so all of them are stopped when the application closes,
and removing the environment is refused while one runs.

The viewer's sequence coverage needs protein sequences, which the results do not hold. It
finds the FASTA of a search made from one, because the engine records that input; a search
on a library records none, so the viewer has to be given it with `--fasta`. The application
keeps one FASTA per results folder for that (`folderFasta` in `app.js`, in the browser
storage beside the remembered folders) and passes it on every "Open in visDIA" of the
folder, from the Results screen and from History:

- a search started in FASTA mode remembers its FASTA, so a library predicted from it before
  the search still gets its sequences when the result is opened later;
- "Choose FASTA…" on a History card sets it for a search on a library the user brought, and
  the card then names the file;
- a search on a brought library forgets what an earlier search in the same folder had, and
  removing a folder from History forgets its FASTA.

Without one for the folder, the Results screen passes the FASTA chosen on the Search screen,
as before. The viewer reads its sequences once, at start, so `viewer::open` stops a viewer
that runs without the FASTA asked for and starts it again with it; an open that asks for
none shows the running viewer as it is (`viewer::serves`).

Every search started here sets `quant.fragment_detail` (`viewerOverrides` in `app.js`,
merged through `derive_config` like the Search screen's fields), so each run also writes
`quant_fragments.parquet`: which fragments made each precursor quantity, with their areas
and weights. The viewer marks those fragments on the chromatograms. The table is small and
changes no other output; a command-line search writes it only when the configuration asks.

`viewer::tests::a_results_folder_is_served_and_stopped` (ignored by default; set
`MUMDIA_TEST_VISDIA_DIR` to a results folder, with the environment installed) starts
the real viewer, fetches its page, checks the reuse, and stops it.

## DIA-NN

The interface can predict a spectral library from a FASTA using DIA-NN, which is
worth doing because an imported library identifies far more peptides than digesting
a FASTA with the built-in predictors.

It **locates** a DIA-NN 2.x the user installed and licensed, and drives it. It never
downloads, bundles or mirrors DIA-NN. The difference from the Python components
above is a licence constraint, not a style choice: DeepLC, torch and mokapot are
open-source PyPI packages whose licences permit redistribution, so `uv` can place
them anywhere convenient. DIA-NN is closed source, absent from PyPI and Bioconda,
forbids redistribution from 1.9 onward, and from 1.9.2 requires a licence file to
activate. Earlier versions offered a download of 1.8.1; it was removed because 1.8.x
writes no Parquet library and every DIA-NN feature here refuses it. The Managed data
card still lists a `diann-1.8.1` folder such a download left behind, so it can be
removed.

Three things hold the boundary, enforced in `diann.rs` rather than only in the
interface:

- `diann::build` refuses until the licence notice is acknowledged, so calling the
  command directly does not bypass it. The Academia edition is non-profit-only, and
  that is a restriction a commercial user can breach without ever noticing it exists.
  Since 2026-10-10 a DIA-NN that is installed and runs counts as acknowledged until
  the user answers (`effective_licence`): installing it meant accepting its licence
  from the vendor. The box is shown ticked with a note saying why, and an explicit
  untick is stored and respected.
- Detection reports a binary as usable only after **running** it and reading the
  `DIA-NN ...` banner out of its output. A file that exists but cannot execute -- a
  Linux binary on Windows, a truncated download, a 1.9.2+ build with no licence
  file -- must not read as ready, or the failure surfaces at the point of use.
- A path the user chose wins over `MUMDIA_DIANN`, PATH and the installer
  directories, and if it stops working that is reported rather than silently
  replaced. DIA-NN's version changes the library it predicts, so a silent switch is
  a silent change of results.

### Building the library from the search screen

The digest parameters live on the Search screen, beside the controls that consume
them, and they apply to both ways of building the library. They used to sit on Setup
in a separate "Predict a library" card while the radio that used them was here, so
invisible state on a screen the user need never have opened decided the search space,
the cache key, and whether the "already built" note was true; the `if (!el) return
dflt` guards made every mismatch silent. That card is gone and this is the only way to
build a library, which also removed the branch that silently overwrote a manually
chosen library pair on every visit to Setup.

A second version of the same mistake lived on until 2026-09-07: the fields sat inside
the DIA-NN block and were read only by the DIA-NN library build, so with the built-in
predictors the engine digested with the preset's values and a missed-cleavage count
typed on the screen reached nothing (the block also carried the two modification
checkboxes twice, with the same ids; only the first pair was read). Now the fields sit
above the two radios, and for the built-in path `start()` asks `derive_config` for a
run configuration that is the selected preset with the fields merged on top
(`settings::derive`), validated by the engine like any saved settings file. `start_run`
still receives an ordinary `--config` path and stays the one tested entry point.

FASTA mode offers two ways to get a library: the engine's built-in predictors, or
DIA-NN predicting one first. The second is the sensitive path -- the ~1,213 against
~10,300 figure is largely this difference -- so a user starting from a FASTA should be
able to take it without first understanding that a library is a separate artifact
built on another screen. It is the selected option whenever DIA-NN can be used (found,
runs, licence acknowledged); otherwise the built-in predictors are selected and DIA-NN
comes back by itself once it can be used, unless the user picked one explicitly. DIA-NN
runs on all cores but two by default, so the machine stays usable during a prediction.

While DIA-NN builds the library the Progress screen is reachable from the menu, shows
the build log, and its "Command being run" panel lists every command the build has
started (prediction, re-export, conversion, decoys, decoy prediction), from
`BuildState::commands`.

**The cleavage rule is one of the digest parameters.** The Cleavage choice lists the
engine's presets (`mumdia-core/src/enzymes.json` through the `enzymes` command:
Trypsin/P, Trypsin, Lys-C, Lys-N, Arg-C, Asp-N, Glu-C, chymotrypsin, non-specific) and
a custom rule in DIA-NN's `--cut` pair syntax (`K*,R*,D*,!*P`). It reaches the DIA-NN
build as `--cut`, the built-in path as `digest.enzyme` / `digest.cleavage_rule`, and the
search-space estimate. Under a rule that cuts every bond peptides are enumerated by
length, so the missed-cleavage field is disabled and the DIA-NN build asks for
`max_len - 1` missed cleavages, the sites a peptide of the maximum length spans; the
GlyGly `--no-cut-after-mod` rule is passed only for a rule that cuts after K. The
application's rule parser (`enzymes.rs`) mirrors the engine's and is tested on the same
`test_vectors`.

**Precursor and fragment m/z limits are digest parameters too.** The Digest card has a
"Precursor m/z" and a "Fragment m/z" range, both empty by default, meaning no limit. A
set precursor range reaches the built-in path as `peptidoforms.precursor_mz_min` /
`precursor_mz_max`, the DIA-NN build as `--min-pr-mz` / `--max-pr-mz`, and the
search-space estimate, which counts only the charge states whose approximate m/z (from
the peptide length at a mean residue mass) lies inside. A fragment range reaches
`predict_frag.fragment_mz_min` / `fragment_mz_max` and DIA-NN's `--min-fr-mz` /
`--max-fr-mz`, and is passed to the decoys' prediction as `predict_decoys.py
--diann-arg`, so targets and decoys keep fragments from the same range. An empty field is
neither written into the configuration nor passed to DIA-NN (which then applies its own
defaults), so a request without limits is the one it always was. The natural precursor
range is the span of the acquisition's isolation windows; a narrower one loses the
identifications outside it. There is no automatic range from the selected spectra yet.

A set limit must be a plausible m/z (`src/mzlimits.rs`, mirrored by `mzProblems` in `app.js`):
precursor limits from 100 to 6,000 with the upper one at least 300, fragment limits from 50 to
4,000 with the upper one at least 200, and the lower limit of a pair below the upper one. The
two floors are DIA-NN's default lower limits, below which a range without a lower limit of its
own is empty. A highest fragment m/z of 1 once reached DIA-NN as `--max-fr-mz 1`, which
generated 0 precursors, and the build failed two steps later in the importer. The Search screen
shows a problem under the fields as it is typed, Start and Build library only refuse it by field
and value, the backend refuses it again in `diann::build` and in `derive_config` (the built-in
path), and `setups.rs` refuses a setup that carries one on reading and on writing. A field whose
text the number input cannot read (`1,800` in a locale with a decimal point; the input then
reports an empty value) is refused rather than read as no limit. The inputs' `min` is the
lowest plausible value: with `min="1"`, an arrow key, the spinner or the mouse wheel on an empty
field wrote 1 into it. The mouse wheel leaves a focused m/z field rather than stepping it.

When DIA-NN reports "0 precursors generated", or the library it wrote has no rows (the Parquet
footer's `num_rows`, read without a Parquet library), the build stops before the importer and
says which digest settings and m/z limits it used. A step that exits non-zero quotes its last
lines of output (stderr for a Python helper) in the error, and names the script it ran; the full
log stays on the Progress screen.

**A predicted library is cached, content-addressed.** It depends on the FASTA's bytes
and the digest parameters and on nothing else: not the mzML, not the thread count. So
`library_cache_dir` keys it on a digest of the FASTA plus every parameter that changes
the output plus the DIA-NN version, and the search reuses it. Without that, offering
this on the search screen would promise a whole-proteome prediction on every run. The
DIA-NN version is in the key because its version changes what it predicts, and reusing
a library across versions would silently change results. The thread count is
deliberately out, because including it would miss the cache for nothing. The cleavage
rule enters the key only when it is not Trypsin/P, the rule every earlier build used,
so libraries cached before the choice existed are still found; the m/z limits enter it
only when set, for the same reason.

`cached_library` requires **both** tables. A build interrupted between writing them
would otherwise read as a usable cache entry and the search would fail on a missing
file after the interface had said it was reusing a library.

**The chain lives in the frontend, deliberately.** `start_run` is the one path with
end-to-end tests and it stays untouched: by the time it is called, this is an ordinary
library-mode search. The cost is that a webview reload during the build loses the
chain. The cache is what makes that acceptable -- press Start again and the library is
already there -- and moving the chain into `run.rs` would mean a second state machine
in the code that actually spawns searches.

### What it runs

The three steps documented in the top-level `README.md`, in order: DIA-NN predicts,
`import_diann_lib.py` maps the result into the MuMDIA schema, and
`make_reverse_decoys.py` adds the decoy population, `predict_decoys.py` has DIA-NN predict
the decoys' spectra in place of the copied target intensities. The last also sorts by precursor
m/z and re-indexes `candidate_id`, both of which the fragment index rejects a
library for lacking. On success the two tables are selected on the search screen
automatically, because the alternative is retyping two long paths.

MuMDIA reads only the library. Invoking DIA-NN is not reading its source, so the
clean-room boundary is unchanged.

Everything after the prediction (the re-export of a `.speclib`, the import, the decoys and
their prediction, then the completion marker) is one function, `diann::convert`, and its
three Python steps are `diann::conversion_steps`. The import of an existing DIA-NN library
below runs the same function, so the two cannot drift apart; a unit test holds the
builder's step list to the arguments it ran before the conversion was shared.

### Importing a DIA-NN library

The spectral-library tab takes either the two MuMDIA tables or a **DIA-NN library**: a
fragment-level Parquet library (DIA-NN 1.9 and 2.x) or DIA-NN's binary `.speclib`. Choose
the file and an empty output folder and press "Convert the library"; the Progress screen
shows the steps and their commands as for a library build, Stop cancels it, and on success
the two tables are filled in under "MuMDIA library tables", ready for the search.

What runs (`diann::import`, the `diann_import` command):

1. **The file is checked first** (`inspect_library`), before DIA-NN or Python is asked
   for anything. A `.parquet` must carry every column `import_diann_lib.py` reads
   (`DIANN_LIBRARY_COLUMNS`: modified and stripped sequence, precursor charge and m/z,
   RT, product m/z, relative intensity, fragment type, series number and charge). Only
   the Parquet footer is read, so the check is immediate on a library of any size. The
   refusals say what the file is instead: a DIA-NN search report (precursor columns, no
   fragment columns), a MuMDIA table already (select it directly), not Parquet at all, or
   truncated. A `.tsv` library is refused by name with the DIA-NN command that writes it
   as Parquet. A `.speclib` is only checked for being non-empty; DIA-NN is its check.
2. **DIA-NN is required, and its absence is a refusal** (`import_refusal`), not a
   fallback. Decoys built without it could only copy their targets' fragment intensities,
   which made the reported FDR optimistic (a paired entrapment FDP of 1.68% at a reported
   1%, against 0.85% with predicted decoys), so there is no copied-decoy path. The message
   says why and how to fix it: install DIA-NN 2.x, locate it on the Setup screen and
   acknowledge its licence there. A DIA-NN that cannot write Parquet (1.8.x) is refused
   for both inputs: it cannot re-export a `.speclib`, and the decoy prediction re-exports
   DIA-NN's own prediction too.
3. A folder that already holds `lib_precursors.parquet` or `lib_fragments.parquet` is
   refused, so two libraries cannot be mixed in one pair of tables.
4. `convert` runs: a `.speclib` is re-exported as `diann_library.parquet` in the output
   folder (always, never a Parquet left there earlier, which may be of another library);
   a `.parquet` is read where it is. Then `import_diann_lib.py`, `make_reverse_decoys.py`
   and `predict_decoys.py`, and `mumdia-library-complete.json` records the source
   library, the DIA-NN version and the kept accessions.

**Modifications.** The builder keeps what it asked DIA-NN to place (the importer's default
set for the standard selection, the selection's accessions otherwise). An imported
library's author chose its modifications, so the import passes `--keep-unimod` with every
accession of the modification catalogue (`mods.rs`, the engine's `modifications.json`):
each modification the engine can name is kept, and only precursors carrying one outside the
catalogue are dropped, which the importer reports.

**No FASTA is needed.** The importer takes the protein identifiers from the library's
own `Protein.Names` / `Protein.Ids` columns, and the decoys are reversed target sequences,
so neither the import nor the decoy prediction reads a FASTA. A library whose protein
columns are empty is grouped as `UNASSIGNED` by the engine, as for any imported library.

**Re-mapping to a FASTA (optional, #319).** "Re-map to a FASTA…" maps every peptide of the
library to the proteins of the chosen FASTA instead (`import_diann_lib.py --remap-fasta`,
the rules of `scripts/remap_library.py`, docs/13): a library predicted from one database is
then searched against another, such as the same proteome with contaminants or entrapment
proteins added, or a newer release. An occurrence counts when the Cleavage choice of the
Search screen can produce it (`--remap-cleavage-rule`, the rule text of that preset or the
custom rule); I and L are one residue. Peptides the FASTA does not contain are removed with
their decoys, the protein annotations come from the FASTA's headers, and the log and
`mumdia-library-complete.json` (`remap_fasta`, `remap_cleavage_rule`) record it. Clear
returns to the library's own proteins.

The output folder is the user's, not the content-addressed library cache: the input is a
file the user already has, and converting it again is a choice, not a cache miss. The DIA-NN
threads field of the FASTA tab sets the threads, as for a build.

### A spectral library + a predicted library

A third spectral-library input, "Spectral library + predicted library", merges an empirical
MS2 library into any predicted MuMDIA library before searching (`diann::merge`, the
`diann_merge` command, `scripts/merge_libraries.py`, docs/13). Choose either a DIA-NN
spectral library (`.parquet` or `.tsv`) or MuMDIA empirical tables, the predicted library's
two tables (built from a FASTA or imported), and an empty output folder, optionally add a
DIA-NN report to filter empirical identifications by q-value (`--max-emp-q`) or a FASTA to
re-map proteins to, then "Merge the libraries". Shared precursors take the empirical MS2
spectra while keeping the predicted library's existing paired decoys (no DIA-NN installation
is required); empirical retention times are discarded because LC alignment cannot be
guaranteed, so DeepLC predicts RT uniformly at search time. On success the merged tables
are selected under "MuMDIA library tables", `mumdia-library-complete.json` records the
inputs, and `merge_summary.json` records the counts and spectral cosine quantiles. Because
empirical libraries can carry selection-biased false identifications from the prior search
(1.43% measured entrapment FDP at nominal `q = 1%` on sibling-DIA *E. coli* + human,
docs/13), both the UI and `run` / `run-experiment` warn and recommend strict empirical cuts
or orthogonal DDA/GPF-DIA libraries when strict FDR is required.

### Which predictors the built-in path uses

The built-in path derives the run's configuration from the selected preset, and until
this section existed it took the preset as it was. The preset selected by default is
`diann-library`, which is right for a library predicted or imported before the search and
names no fragment predictor, so a FASTA search that fell back to the built-in path (the
first library option unavailable) predicted its library with the engine's native models. A desktop user searched
twelve timsTOF diaPASEF runs that way: the native intensities left the seed of every run
without a confident anchor, every run was extracted over the whole gradient, and the search
took about ten hours for a small fraction of the identifications, with nothing on the
screen saying why.

`builtin_plan` (`predictors.rs`) now decides, from the selected preset and the selected
files:

- a preset or saved settings file that names `predict_frag.predictor` is the user's choice
  and is kept;
- a preset this application ships that names none (or the engine defaults) is replaced by
  the first recipe whose interpreters `mumdia doctor --json` reports as usable: the
  diaPASEF recipe (`diapasef.json`: AlphaPeptDeep, DeepLC, IM2Deep and the diaPASEF
  extraction, retrace and quantification settings) when any file is a timsTOF diaPASEF
  `.d`, then `fasta-sidecars.json` (MS2PIP, DeepLC), then `fasta-peptdeep.json`
  (AlphaPeptDeep, DeepLC). The digest and modification fields are merged on top of the
  recipe exactly as they were on top of the preset;
- a saved settings file that names no predictor is kept, because replacing it would drop
  the user's edits, and is blocked.

The engine refuses a FASTA library on its native models unless its configuration sets
`predict_frag.allow_native_predictors`, and the application never sets it: the settings
editor does not offer the key and a configuration the application writes never carries it
(`settings::NOT_OFFERED`). So when the plan resolves to native fragment intensities, or to
native retention times that nothing replaces, the plan carries `blocked`: the Search screen
shows it in red under the built-in option (`builtin-warn`), with the fixes (install MS2PIP or
AlphaPeptDeep with the analysis components on the Setup screen, build the library with
DIA-NN, or convert a DIA-NN library on the From a spectral library tab), and Start and Build
library only stay disabled. There is no override in the application. Start asks the plan
again and refuses a blocked one, and `preflight` blocks any FASTA configuration that resolves
to the native models, so a batch or a configuration from the settings editor is covered too.
A diaPASEF `.d` without predicted 1/K0 is a warning instead (`builtin-warn` in amber): Start
opens a dialog that says what the search would cost and starts only on "Start anyway". Each recipe considered costs one
`mumdia doctor`, which imports the interpreters' packages, so the plan runs off the
interface thread and a stale answer is dropped.

The engine reports the other half: a run whose seed left no retention-time calibration is
recorded under `rt_calibration_missing` in its manifest (docs/17, "Seed: no confident
targets"). `read_results` reads it, and the results screen leads with a red banner
(`res-degraded`), "SEARCH DEGRADED: N of M runs had no retention-time calibration", with the
usual causes; a separate-files batch marks each such file in its per-file list.

### Building only the library

"Build library only", beside Start in FASTA mode, predicts the library a search would and
stops (issue #233). No spectra are needed; before it existed the only way to get a library
without searching was to start a search on a dummy spectra file and stop it after the
prediction. Both library sources are covered.

- **DIA-NN** runs `ensureLibrary`, the same build and cache a FASTA search with DIA-NN
  uses, and shows the result card. The library does not depend on the instrument.
- **The built-in predictors** run the engine's `build-library` through the ordinary run
  machinery (`run::Request::build_library`; one engine process, its log, Stop and the
  results-folder reservation). The configuration is derived exactly as for a search
  (`builtin_plan`, then `derive_config` with the digest and modification fields), so the
  engine stores the library in its library cache under the key the later FASTA search
  computes, and that search skips the prediction. The library is written into the
  results folder, with the engine's `library.json`.

"Library for" (timsTOF diaPASEF, or other instruments) is the acquisition the library is
built for. It is set from the selected spectra when there are any, and the user may change
it. `builtin_plan` takes it as an explicit `diapasef` flag, so with no spectra the plan can
still choose the diaPASEF recipe, and the engine receives it as `--ion-mobility on|off`,
the value a search of such spectra passes on its own.

The result card shows the counts, the predictor models, the cache key and the paths, with
"Search with this library" (the spectral-library tab with the two tables), "Copy to
folder…" (`copy_library`: the tables, their reports and `library.json`, whose paths it
rewrites, into an empty folder) and "Reveal". A library-mode search of tables that
`library.json` describes (`library_info`) sets `rt_im_train.library_irt` to the value it
names, which handles the retention times as the FASTA search would; the other settings
are the selected preset's. Converting the library to other formats is not offered.

## Several files

The Spectra picker takes a list. One file is an ordinary search; several mean one of
two different analyses, and the interface shows the choice because conflating them
would be a scientific error rather than a UI simplification. **One experiment is the
default**: files provided together are rescored together, which is also what
`mumdia run` does with several `--mzml`. Searching each separately is the opt-in.

**Search each separately** runs one `run` per file into its own numbered subfolder,
queued in the frontend. Sequential rather than parallel on purpose: a search already
saturates the machine, and two at once would compete for cores and memory while making
the progress display meaningless. The queue lives here so `start_run` stays the single
tested path and each run is an ordinary one; the cost is that closing the window ends
the queue, which the per-file folders make recoverable. The results screen then shows a
per-file breakdown and says the counts are not additive, because these runs share no
FDR estimate and a peptide found in three files is counted three times.

**One experiment** sends every file to `run-experiment`: one pooled rescore, optional
MBR, per-run quant and cross-run LFQ. Three consequences the interface has to state
rather than let a user infer:

- the counts are **experiment-wide**, not per file. The grouped q columns are grouped
  across the whole experiment, so dividing by the number of runs does not give a
  per-file number; the per-file unit is `run_psm_q` in the split tables.
- its `peptides.tsv`, `precursors.tsv` and `proteins.tsv` are **experiment-wide**:
  selected on the experiment-wide q columns, one quantity column per run
  (`quantity_<run>` and `normalised_<run>` for precursors, `lfq_<run>` for protein
  groups), no per-run TSVs. The results view lists `precursors.tsv` (every precursor
  accepted on `precursor_q`), the file behind its precursors count. `read_results` takes
  the counts from `scored_combined.parquet` and flags the result `experiment_wide`,
  which is what drives the banner.
- per-run artifacts go to `<out_dir>/<name>/`, so the stage list looks sparse until
  the pooled phase. `<name>` is the input file's name without its extensions, sanitised
  to a portable directory name (`A0_1EX8741FD.raw` gives `A0_1EX8741FD/` and the columns
  `quantity_A0_1EX8741FD`, `lfq_A0_1EX8741FD`); the engine derives it, the manifest maps
  it to its input under `experiment.run_inputs`, and the progress view orders the files
  by the same derivation (`run.rs`, `default_run_names`, tested against the engine's
  table `ci/run_name_cases.json`).

For an experiment, each file has a **Condition** field, and the **One experiment** option
has a **Normalisation** choice and the conditions button directly under it, above **Search
each separately**. Fields and choice are shown only while One experiment is selected for
several files; for separate searches and for a single file they are hidden and nothing of
them is sent. The conditions are suggested from the file names with the rule visDIA's
Quant QC page uses (a `Condition_X` / `CondX` token names `X`; otherwise the
replicate token and the tokens every file shares are removed), until the user types one;
"Suggest from the file names" restores the suggestions. They go to the engine as one
`--condition` per file, in the order of the list, whenever any file has one, so the manifest
records them (`experiment.conditions`). The Normalisation choice sets
`quant.normalisation_scope` of the run's configuration: **None** (`none`), **All samples**
(`all`, the default, which leaves the configuration as it is) or **Within each condition**
(`condition`), which needs a condition for every file and is refused before the search
starts otherwise. It changes the cross-run quantities (`lfq_<run>`, `normalised_<run>`) and
`lfq_size_factors.tsv`, not the identifications (docs/12, "Normalisation scope"). The
results view does not show the size-factor table yet.

A DIA-NN-predicted library is built **once** for the whole selection, not per file:
the library depends on the FASTA and the digest parameters, not on the spectra.

The backend refuses two things rather than guessing: a pooled experiment with fewer
than two files, and the same path selected twice (which would search one file twice
and pool the result with itself, inflating the evidence for those peptides).

## Prescreen, bands and modifications on the Search screen

Three engine settings that change how large a search is are on the Search screen, so
that turning them on does not need a settings file. Each becomes a configuration path
merged on top of the chosen preset through `derive_config`, the same route the digest
fields take, and the engine validates the result before anything starts. With all three
at their defaults (prescreen off, automatic bands that resolve to one band, the standard
modifications) the preset reaches the engine unchanged in library mode, except for
`quant.fragment_detail`, which every search started here sets for the viewer (see
"visDIA, the results viewer").

**Prescreen** (`prescreen.*`, docs/34). The screen says what it is for and what it
costs: a candidate it removes can never be identified, so it trades identifications for
time and memory (immunopeptidomics end to end: -3.5% peptides, -25% wall time, half the
memory). Off; before prediction without retention times
(`score_before_prediction` with `crowding_exponent = 0.25`, the no-RT score docs/34
measured); after the retention-time calibration (`enabled`); or the database-free tag
prefilter (`tag_prefilter`). Light, balanced and stringent map to a target of 0.25 and
to the `balanced` and `stringent` presets. The two modes before prediction are
single-file only (`run-experiment` refuses them), and the mode after calibration cannot
be combined with bands (config validation refuses it), so the screen refuses both
combinations before a library is built or a run starts, and says which choice to change.
On diaPASEF input the engine refuses all three modes (they group the spectra by m/z
window only; docs/35_diapasef.md), so the screen refuses any prescreen there too, naming
the files, and the band plan sizes the whole library instead of what a prescreen keeps.

**Bands** (`groups.window_groups`, `groups.parallel`, docs/33). Automatic, off, or a
custom count. The automatic plan (`sizing::band_plan`) takes the machine's physical
memory (`GlobalMemoryStatusEx` on Windows, `/proc/meminfo` and the cgroup v2 limit on
Linux, `sysctl hw.memsize` on macOS), a budget of 60% of it and never more than all but
6 GB, and a memory model fitted to the docs/33 peaks: about 4 GB per band plus about 2
GB per million library precursors in the band (the 44.6M-precursor band of the 203M
immunopeptidomics library peaked at 96 GB; the unbanded 10.9M HYE library at 16.5 GiB,
so the model is conservative on tryptic data). It bands only when the unbanded estimate
exceeds the budget, because bands repeat fixed work and do not change identifications,
uses the fewest bands that fit, at most 64, and runs as many at once as the budget
holds, below the thread count with at least four threads each. Automatic re-sizes the
inputs at Start, so a plan computed before the last change cannot decide the run.
"Automatic" that resolves to one band leaves the preset's own `groups` block alone;
"Off" and "Custom" write it.

diaPASEF input is searched in one piece. The engine refuses bands on spectra that carry
1/K0: the grouped search pools its bands' seeds and calibrations on m/z only, so the
bands would lose the 1/K0 calibration and windows (docs/35_diapasef.md; implementing
them is issue #350). The diaPASEF recipe also turns on retrace, which config validation
refuses with bands. When a selected input is a timsTOF diaPASEF `.d` (the same
`vendor_of` check that labels it in the file list), "Automatic" is one band and writes it
over the preset's own `groups` block (`sizing::in_one_piece`). The note under Bands says
so, and says when the estimate exceeds the memory budget. It then names the lever that
works on diaPASEF input, `extract.windows_in_flight` set to 1 on the Settings screen: a
memory setting with identical output, which bounds extraction's fragment-peak matches,
the largest part of a diaPASEF search's memory (docs/35_diapasef.md section 16). A smaller
search space (a smaller library, for an existing one) or a machine with more memory also
helps. A "Custom"
count above one on such input is refused before Start. Start checks every file again
first, so a `.d` added while it was still being copied, which reads as a plain Bruker
`.d` until its `analysis.tdf_bin` is there, is planned on what it is when the search
starts. In a pooled experiment one diaPASEF input makes the whole search one band (the
engine refuses bands for the experiment). In a batch searched separately each file is
its own run: the diaPASEF files take one band and the other files keep Automatic's plan,
from a second configuration (`search-derived-other.json`).

The size comes from the library footer in library mode (`mumdia inspect`, rows only)
and from the FASTA otherwise (`sizing::fasta_space`): a digest under the screen's
cleavage rule with its missed cleavages and lengths (every window of the length range
for a non-specific rule), N-terminal Met excision, every charge in range,
one paired decoy per target, and each distinct peptide's modified forms counted exactly
as the elementary symmetric sums of its sites' alternatives up to the variable maximum.
On the E. coli FASTA with the engine defaults it gives 1,925,388 precursors against the
engine's 1,922,388, in 0.23 s for a debug build. A prescreen before prediction scales
the planned size by the fraction its strength is expected to keep.

**Modifications** (`peptidoforms.fixed_mods`, `variable_mods`, `max_variable_mods`).
The list is the engine's catalogue, `rust/mumdia/crates/mumdia-core/src/modifications.json`,
embedded in both the engine's mass table and this application (`modifications`
command), so every name offered is one the engine accepts and a new entry appears in
both at once. Each residue chip cycles variable, fixed, not searched; the quick sets come
from the same file; a filter narrows the list by name, label, residue, group or accession.
An entry may carry a plain-language `label`, shown under its name, for a UniMod name that
does not say what it is: typing "homocysteine" finds `HCysThiolactone` (UniMod 1270,
N-homocysteinylation of K) and `HCysteinyl` (UniMod 1271, S-homocysteinylation of C). Two
fixed modifications on one residue, or a fixed and a variable one, are reported as the
selection is made and refused at Start, because the peptidoform stage would refuse them
mid-run. A DIA-NN build carries the whole selection (see below). The selection is
remembered between sessions in browser storage, as a convenience only; a setup keeps it
reliably, with the rest of the search (see "Setups").

A modification whose catalogue entry lists `termini` also has a terminal chip: Acetyl
offers "Prot N-term", protein N-terminal acetylation, and the quick set "Protein
N-terminal acetylation" selects it as variable. A terminal site is saved and sent as
`{"residue": "*", "name": "Acetyl", "position": "protein_n_term"}`
(`peptidoforms.*_mods[].position`, docs/05_digest_peptidoforms.md, "Terminal
modifications"); a residue site keeps the form it always had. A fixed N-terminal site
beside a second fixed or a variable one is reported like two modifications on one residue.
The planned library size counts the terminal site on the peptides that start a protein,
Met-retained and Met-excised, as one more variable site.

Validated 2026-10-05: the Search screen driven in headless Edge with a mocked command
bridge (catalogue, sets, filter, conflicts, the derived overrides at Start), and the
derived configuration run end to end on the smoke fixture: the prescreen before
prediction and two bands each identify the planted peptides as the plain run does
(110 and 115 of 160 against 116). The fixture cannot judge a large modification set:
with about 150 true peptides the `(d + 1) / t` floor puts one extra decoy peptide above
1%, so that measurement is a real FASTA search.

On the Orbitrap AIF E. coli file (`bench/prescreen/ps_mods.sh`, MS2PIP + DeepLC, `nn_torch`,
stripped peptides at 1%, mean of 3 NN seeds, EPYC 9354, 64 threads):

| arm | peptidoforms predicted | peptides at 1% | wall | peak RSS |
|---|---|---|---|---|
| carbamidomethyl C, oxidation M | 1,922,388 | 10,632 | 8:39 | 26.7 GB |
| + Phospho STY, Acetyl K, Deamidated NQ | 8,750,640 | 9,987 | 38:37 | 89.6 GB |
| the same + prescreen before prediction | 3,217,290 | 9,945 | 12:15 | 26.4 GB |

The larger search space costs 6.1% of the peptides, which is the FDR price of 4.6x the
candidates on a sample without enriched modifications. The prescreen before prediction
then removes 63% of the peptidoforms before MS2PIP and DeepLC, for -0.4% peptides (seed
spreads of 40-90), 3.2x less wall time and 3.4x less memory.

DIA-NN builds take the same selection (`ModPlan` in `diann.rs`): carbamidomethyl C is
`--unimod4`, every other modification `--fixed-mod` / `--var-mod UniMod:<id>,<mass>,<residues>`
under `--var-mods <max>`, plus `--no-cut-after-mod UniMod:121` for GlyGly K. A terminal site
is an argument of its own with DIA-NN's site token, `--var-mod UniMod:1,42.010565,*n` for
protein N-terminal acetylation (`n` for the peptide N-terminus), and the importer keeps the
leading `(UniMod:1)` DIA-NN writes as the ProForma group `[Acetyl]-`. The standard
selection keeps its arguments and cache key, so existing cached libraries are reused, and
the importer is told which accessions to keep (`--keep-unimod`). Checked with DIA-NN 2.2.0
on 60 E. coli proteins with Phospho STY, GlyGly K and Oxidation M: all 33,885 target
precursors imported, and the decoy builder's mass check at 0.02 ppm median.

## Vendor formats

The Search screen accepts vendor formats as well as mzML, because a user who has no
mzML is exactly the user this application is for. The engine does the conversion
(`raw.rs`); the application installs what it can and locates the rest.

**Two pickers, not one.** Three of the five vendor formats are directories: Bruker
and Agilent `.d`, and Waters `.raw`. A file dialog cannot select a directory, so
Spectra has both "Choose file..." and "Choose folder...", and both write the same
state slot.

**Thermo is installed; everything else is located.** ThermoRawFileParser is
Apache-2.0 and from CompOmics, so this is an ordinary managed component and the
contrast with `diann.rs` is the point: no licence notice, no acknowledgement gate,
no installer hand-off. Press Install. The URL and SHA-256 are still pinned and
verified, because the bytes get executed, but that is a supply-chain measure rather
than a licence one.

ProteoWizard `msconvert` covers Bruker, SCIEX, Agilent and Waters and is **not**
installed, because its vendor readers bundle each instrument maker's own libraries
under those makers' terms, which the user accepts when they obtain ProteoWizard. The
Setup screen shows whether one was found and offers a link to get it; `open_url`
is an allowlist of three project URLs rather than a general opener, because a
shell-adjacent opener reachable from the webview is how a link becomes a command.

The 2.0.0 self-contained builds are used rather than the much smaller 1.4.5 zip.
1.4.5 is a managed .NET Framework build needing Mono on Linux, and "install Mono
first" is the step that loses the user this feature exists for. The self-contained
builds carry their own runtime, at about 50 MB. A 1.4.x install already on the
machine still works: the engine runs a managed `.exe` under Mono.

Two things worth knowing:

- **The peak census is skipped for any vendor format.** `peak-census` would convert
  the whole file first, which is minutes of apparent hang the moment someone picks a
  file. The note under the picker says conversion happens at search time and that
  peak statistics arrive then. This is a deliberate gap: the users most likely to
  need advice on `--top-peaks-ms2` are the ones least likely to have an mzML, and
  they get it during the run rather than before it.
- **Preflight blocks a vendor format whose converter is missing**, naming which
  converter, rather than letting the engine fail after the interface has switched to
  the progress screen. The converters are asked of the engine with the request's own
  configuration (`doctor --json --config`), so one named in `convert.thermo_raw_parser`
  or `convert.msconvert` counts, and the rule is the engine's: a Thermo `.raw` with the
  parser at `auto` and only msconvert present runs, with a note; a parser the
  configuration names and that is missing blocks, as it errors in the engine
  (docs/29 #13).
- **Bruker gets an ion-mobility warning** on the Setup screen and under the picker.
  MuMDIA's pipeline is 3D, so diaPASEF loses the separation that makes it selective.
  Saying so is the difference between a user reading a low count as a MuMDIA result
  and reading it as the cost of a discarded dimension.

`thermo::needs` and `thermo::label` duplicate the engine's `raw::detect` rather than
importing it, because the application spawns the engine binary and does not depend on
its crate. `vendor_detection_matches_the_engines_own_rule` asserts the two agree; if
they drift, the interface either blocks a file the engine would convert or admits one
it will not. The file-versus-directory question is answered in the backend, through
`vendor_of`, because the webview cannot stat a path.

## History

There is no history database. The interface remembers the output folders it has used
(`mumdia.folders` in the webview's local storage, the 500 most recent; when the cap pushes
older folders out, History says how many), and the `history` command reads each folder back
on every visit. A folder is a completed search when the engine wrote the manifest that ends
a search: `manifest.json` for a single `run`, `experiment_manifest.json` for a
`run-experiment` ("One experiment" mode). The counts come from
`psms_scored.parquet.report.json` or `scored_combined.parquet.report.json`, the engine
version from the manifest, and the finish time from the scored report's modification time.
These are all JSON sidecars of the results tier, so a folder at any retention tier
(`output.retain`, "Files kept after a search" among the common settings; unless it is set
there the application passes none, so its searches end at the engine's default, `evidence`) still reads back, and the folder name does not matter (runs named after their inputs,
#274).

Every remembered folder comes back with a status, so nothing leaves the list without a
reason (#282). On library searches, History cards also offer a "Choose FASTA..." button
so visDIA can render sequence coverage (#417). Completed searches are listed first,
newest first; the others follow, greyed, with what was found:

| status | meaning |
|---|---|
| running | a search started by this application is writing to the folder now |
| did not finish | search output but no manifest: the search failed, was stopped, or is still running in another window |
| not a completed search | no search output, a library build (`library.json`), or one run inside an experiment (add the experiment folder) |
| folder not found | moved, renamed or deleted |

"Remove" forgets such a folder; it never deletes anything. "Add an existing output folder…"
picks a folder (a search run from the command line, another machine's results, or one the
list lost), checks it with `history_check`, and adds it only when it is a completed search;
otherwise it says why not.

## Settings

The editor is generated from `configs/config-schema.json`, which
`ci/gen_config_reference.py` emits from the same parse of `config.rs` that produces
the reference document, staleness-checked in CI beside it. Nothing about a setting
is written in the interface, so it cannot describe a parameter the engine does not
have.

### The example configurations are compiled in

`configs/examples/*.json` are `include_str!`-ed into the binary and written to the
per-user data directory on demand, the same treatment the settings schema and the
requirement files get, and for the same reason: they live outside `src-tauri` and a
Tauri resource path containing `..` does not work (the list form produces a literal
`_up_` directory, the map form fails with "Access is denied").

This is not a packaging nicety. `preflight` refuses a configuration that needs no
Python sidecar, and the engine's own defaults are exactly that configuration, so a
run with no `--config` is always blocked. With no presets to offer, the packaged
application could not start anything: the blocker told the user to choose a preset
that uses retention-time modelling while the list was empty. A copy beside the
executable, or in the repository during development, still wins over the compiled-in
ones. From the folder they are written to, only the compiled-in names are offered: "My
settings" and a search's derived configuration are written to the same folder
(`settings::config_dir`), and until #297 a packaged application offered them as presets
after the first search.

Saving writes only the difference from the defaults. `Config` is
`deny_unknown_fields` with serde defaults, so that is a valid configuration, and it
means a later release that improves a default still reaches someone who saved
settings today. Every save is validated by the engine before it is offered for use.

The Settings screen shows a short list of common settings first, under plain names
(`COMMON_SETTINGS` in `app.js`: rescoring model, FDR threshold, tolerances, retention-time
window and calibration, gate, competition unit, match-between-runs, rescoring seeds, files
kept after a search), and
every other parameter in a collapsed "In-depth settings" section that a search or "only
changed" opens. Both are generated from the schema; only the choice of the common few is
written by hand, and a path the schema lacks is skipped.

The application opens on the Setup screen, and the Search screen's preset is
`diann-library` when that preset is available.

The editor starts from the preset selected on the Search screen, not from the engine
defaults: `config_overrides` flattens the preset file into the same dotted paths the
form uses (`settings::flatten`, the inverse of `nest`), so the saved file is the
preset plus the edits. Until 2026-09-07 it started from the defaults, and saving with
a preset selected silently dropped the preset's predictor, rescorer and interpreter
choices. Selecting another preset re-seeds the form and says so. Any field the schema
marks `not yet wired` is shown with that label and cannot be edited; as of v0.18.1,
`configs/config-schema.json` carries no `not yet wired` fields.

"Save and use" with no setting different from the preset the form started from selects
that preset itself rather than writing an identical "My settings", so the search reads the
preset file as it would had nothing been edited (since #297; see "Setups").

## Setups

A setup is how a search is set up, kept under a name (Phospho, Label-free) or saved to a
file to use it on another computer or send it to a colleague (#297). The Setups card at the
top of the Settings screen saves the current one in **My setups** or to a file, loads one
from a file, and lists the saved ones with Load, Rename, Save to a file and Delete. The
backend owns the file (`src/setups.rs`: the envelope, the format version and its migration,
the named setups); the frontend reads the content from the two screens and puts it back
(`captureSearch`, `captureEngine` and `applySetup` in `app.js`), because that is where their
state lives, and checks it there against the screens' own choices, the modification
catalogue, the cleavage presets and the settings schema.

### What a setup holds, and what it leaves out

| part | what it holds |
|---|---|
| `engine` | the built-in preset the Settings screen's values start from (`preset`; `null` for the engine defaults), the settings changed from it (`changes`, nested like a configuration file) and the preset's settings returned to the engine default (`reset`, by name) |
| `search_space` | From a FASTA or from a spectral library; MuMDIA tables or a DIA-NN library to convert; DIA-NN or the built-in predictors for a library built from a FASTA; Library for |
| `digest` | the cleavage and a custom rule, missed cleavages, peptide lengths, charges, and the precursor and fragment m/z limits (`null`: no limit) |
| `modifications` | the fixed and the variable sites in the engine's form (`{"residue": "S", "name": "Phospho"}`, a terminal site with `"residue": "*"` and its `position`), and the variable maximum per peptide |
| `experiment` | One experiment or Search each separately, and the normalisation |
| `prescreen` | when, and how strongly |
| `bands` | Automatic, Off or Custom, and the custom counts |
| `ztscan` | whether the ZT Scan analysis runs for ZT Scan files (`true`, the default) and a Q1 half-width the user typed (`null`: each file's own) |

Left out, because they belong to a dataset or to a computer rather than to a search: the
spectra, the FASTA, the library tables and every folder; the conditions of the files; the
Threads and DIA-NN threads counts; and the engine settings that say where programs and
caches are or how much of the computer a search may take (`LOCAL_SETTINGS` in `app.js`):
`convert.thermo_raw_parser`, `convert.msconvert`, `predict_frag.sidecar_script_dir`,
`rescore.features_file`, the two cache locations
(`predict_frag.library_cache`, `rt_im_train.deeplc_projection_cache`), the parallelism and
memory limits (`convert.parallel_conversions`, `extract.windows_in_flight`,
`extract.max_footprint_gib`, `extract.hit_budget_gib`, `extract.memory_budget_gib`, `features.chrom_loaders`, `rescore.max_feature_matrix_gib`,
`rt_im_train.deeplc_predict_shards`, `experiment.parallel_runs`,
`experiment.overlap_front_threads`) and `experiment.conditions` (conditions by run name).

The interpreters (`INTERPRETER_SETTINGS`: `predict_frag.ms2pip_python`, `peptdeep_python`,
`deeplc_python`, `im2deep_python`, `rescore.python`, `mbr.python`) are carried as `"auto"`
instead of a path. A path is this computer's, but a search that needs an interpreter cannot
do without one: the engine refuses `rescore.classifier = nn_torch` without
`rescore.python`, and MS2PIP, DeepLC and IM2Deep without theirs, so leaving them out would
have made a setup started from the engine defaults unusable elsewhere. `"auto"` finds the
receiving computer's interpreter.

Saving says which settings it left out and which paths it wrote as `"auto"`, and loading a
setup keeps the receiving computer's own values of both kinds, an interpreter path it named
included. History is not part of a setup: it is this computer's list of results folders.

Bands are kept as chosen. Automatic plans the search for the computer it runs on, and is
the choice to share; Off and a Custom count are the sender's decisions, which the
receiver's memory may not hold.

### The file

```json
{
  "format": "mumdia-desktop-settings",
  "version": 1,
  "name": "Phospho",
  "created_by": "MuMDIA 0.19.0",
  "created": "2026-11-12T09:30:00Z",
  "settings": {
    "engine": {
      "preset": "diann-library",
      "changes": { "rescore": { "seeds": 3 } },
      "reset": ["extract.apex_rt_prior_s"]
    },
    "modifications": {
      "fixed": [{ "residue": "C", "name": "Carbamidomethyl" }],
      "variable": [
        { "residue": "S", "name": "Phospho" },
        { "residue": "T", "name": "Phospho" },
        { "residue": "Y", "name": "Phospho" }
      ],
      "max_variable": 3
    },
    "...": "and the other parts in the table above"
  }
}
```

JSON, so a setup can be read and reviewed. `format` identifies it; `version` is the
version of this format, not of the application, and changes only when a setting is renamed
or reshaped. The engine part is the difference from a named preset rather than every
value, for the reason saved settings are the difference from the defaults: a later
release that improves the preset still reaches a setup saved today, and the file says in
two lines what was changed.

**Backward compatibility.** A file written in an older format is brought up to date one
version at a time before it is checked (`setups::STEPS`, one step per older version, which
a format change adds; version 1 is the first, so there are none yet, and a test runs the
hook with two made-up steps). A file saved by this version therefore keeps loading in later
ones. A file from a newer format is read as far as this version understands it, with a
warning that says so, and never refused for its version alone.

### Loading

Load from a file, or Load in My setups, reads and checks the setup and shows what it would
change, one line per setting (`Missed cleavages: 1 → 2`, `rescore.seeds: the engine
default (1) → 3`, `Preset: the preset "diann-library" → the preset "fasta-sidecars"`), with
whatever there is to know first. Nothing changes until Apply; Cancel changes nothing.

- **A value this version cannot use refuses the whole setup**, and the message names the
  field: `settings.digest.missed_cleavages (Missed cleavages) must be a whole number of 0 or
  more, not "two".` So do a modification the catalogue does not have, a cleavage
  `enzymes.json` does not have, a preset this version does not offer, an engine setting of
  the wrong type or outside its choices, and a site both fixed and variable. When the
  engine settings change, the engine checks them first (`check_settings`: `doctor` on a
  scratch file, never the file a search uses), and a configuration it refuses refuses the
  setup with its message.
- **A setting this version does not know is listed and left out**, never dropped silently;
  for a file from a newer format the list says the settings come from the newer version.
- **A machine setting in a file** (written by hand, or by another tool) is listed and left
  out, and this computer's own value is kept; an interpreter path in a file is read as
  `"auto"`, and an interpreter this computer named is kept.
- Edits on the Settings screen that were not saved and used are replaced, and the summary
  says so; a library built with DIA-NN that DIA-NN cannot build on this computer yet is
  said too (the built-in predictors are used until it can, as for a new search).

A setup that holds only some settings (one written by hand) sets those and leaves the rest
as they are. Loading from a file also keeps it in My setups, unless that box is cleared.
The engine settings that are exactly the preset's select the preset itself; changed ones
are saved as "My settings", as "Save and use" saves them, and used by the next search.

### Saving

"Save in My setups" and "Save to a file…" take the name in the Name field. Edits on the
Settings screen that were not saved and used yet are saved and used first, so a setup is
always what the next search here runs, and saving says so. A name already in My setups
(compared without case, as Windows and macOS folders compare file names) is replaced only
when the user confirms. What is saved is checked with the rules of a load, so whatever is
saved loads.

Named setups are kept in `setups/` in the default folder (`%LOCALAPPDATA%\MuMDIA\setups`,
`~/.local/share/MuMDIA/setups`, or under `MUMDIA_DATA_DIR`), beside `storage.json`, one
file per setup in the format above, so one can also be copied out by hand. Not in the
storage folder: that folder holds what can be built or downloaded again, a change of
storage folder copies nothing, and its `configs/` is offered for removal on the Managed data
card, while a setup is the user's own work. Uninstalling does not remove them; the card
says where they are.

### The same search on the other computer

Loading a setup on a fresh profile reproduces the configuration a search there passes to
the engine. `ci/test_desktop_ui.mjs` saves setups on one profile and loads them on another,
with the real settings schema, modification catalogue, cleavage presets and example
presets, and compares the configuration each search would hand the engine (the Search
screen's `runOverrides` merged onto the preset or onto "My settings", as `settings::derive`
merges them): identical, except the left-out machine settings, which are each computer's
own. The cases are a phospho search from a FASTA with a custom cleavage, a terminal
modification, the prescreen, custom bands, the ZT Scan analysis off and a typed Q1
half-width; edits without a machine setting (identical "My settings" and configuration); a
preset used as it is (the preset file on both sides, nothing written); ZT Scan files with
the analysis on; and the neural rescorer from the engine defaults, whose interpreter is
carried as `"auto"` (the emulated `check_settings` applies the engine's rule that it needs
one). `src/setups.rs` tests the file: what is written reads back as the same settings, the
refusals, a newer and an older format, names and the store.

The ZT Scan analysis sets the library's search space while it is on (docs/37_ztscan.md,
"The library for a ZT Scan search"). A setup holds the user's own values: for a setting the
analysis set and the user has not changed since, the value it replaced. Loaded where ZT
Scan files are selected, the analysis sets its values over them again, so the search is the
same; loaded without, they are the user's own. A value the user changed after the analysis
set it is stored as theirs, and the analysis sets its own again when such a setup is loaded
for ZT Scan files: the one case in which the loaded search differs, and the user changes
it again.

The card has not been clicked through in a packaged application: the Rust and frontend
tests above drive it, as they drive the other screens.

## Testing

    cargo test --lib                 # unit tests, no engine needed

    # end to end, against a real engine and the fixture ci/smoke.sh generates
    MUMDIA_BIN=... MUMDIA_TEST_MZML=... MUMDIA_TEST_FASTA=... cargo test

    # the real component installation; downloads several hundred megabytes
    MUMDIA_TEST_INSTALL=1 cargo test the_primary_environment

    # the process-tree kill. NOT run in CI, and not on a machine you share
    MUMDIA_TEST_KILL=1 cargo test kill_tree

`MUMDIA_TEST_KILL` is opt-in because that test terminated a GitHub runner twice. The
first time is explained: the group kill had no guard and could signal the runner's
own process group. The second time it did it again with the guard in place, which
should have permitted a group signal only for a child verifiably in its own group,
and that is not accounted for. The gating follows from not knowing rather than from
a diagnosis.

The consequence, stated plainly: the Unix group-kill path in `kill_tree` is covered
by nothing automated. The guard's decision is tested without acting on it, and the
kill itself is verified on Windows, where `taskkill /T` addresses a process tree
rather than a group.

## Packaging

`cargo tauri build` produces an `.msi` on Windows and an `.AppImage` on Linux. The
Tauri resources are the engine and `uv` in `binaries/` beside the application, and
the Python workers in `binaries/scripts/`, all staged there by `release.yml` from the
same checkout. The workers are not optional: the engine resolves its relative
`sidecar_script_dir` against its own directory and accepts that directory only when
it holds a worker file. The 0.1.0 installers shipped `binaries/scripts/` with its
README alone, so DeepLC, the neural rescorer, mokapot and the DIA-NN import all
failed at the point of use; `release.yml` now stages `scripts/*.py` and opens every
bundle it built (`msiexec /a` on Windows, `--appimage-extract` on Linux) to assert
the console, the engine, `uv` and the workers are inside and the engine runs.
On Windows the build also passes `--config src-tauri/tauri.vcruntime.conf.json`,
which merges the Visual C++ runtime into the MSI ("The Visual C++ runtime" above), and
the same inspection checks that it is there.

Everything else the application needs from the repository is compiled in with
`include_str!`: the settings schema, and the three requirement sets. That is both
simpler and more robust than shipping them as files, and it costs nothing in
freshness, because all three are generated from sources that require a rebuild
anyway. It also avoids two Tauri packaging traps found while building the first
installer:

- in the resource LIST form, a `..` source keeps its shape, so `"../../configs/*"`
  installs to `<install>/_up_/_up_/configs/`, where nothing looks for it. This was
  read out of the generated WiX source, not guessed;
- in the resource MAP form, which does let a destination be named, a `..` source
  fails the build outright with `Access is denied`.

Verified on Windows: a 29 MB installer containing `mumdia-console.exe` with
`binaries/mumdia.exe` and `binaries/uv.exe` beside it, and no `_up_` directory. That
inspection did not look inside `binaries/scripts/`, which is how the missing workers
reached 0.1.0; the workflow check above does.

### The Linux engine is a GNU build, not musl

The engine's own release archives are musl and stay musl. Inside an AppImage they do
not survive: `linuxdeploy` runs `patchelf` over every ELF binary it bundles, and a
static-pie musl binary comes out with `RUNPATH [$ORIGIN]` injected and segfaults
immediately. Verified by extracting a built AppImage and running the engine inside
it; `uv`, dynamically linked, survived the same treatment untouched.

Nothing is lost. musl would buy portability if the bundle had no other glibc floor,
but the Tauri host links WebKitGTK and sets that floor regardless.

### Where the engine actually sits in each bundle

    MSI       <install>/mumdia-console.exe
              <install>/binaries/mumdia.exe

    AppImage  usr/bin/mumdia-console
              usr/lib/MuMDIA/binaries/mumdia

Note that the AppImage does NOT put the engine beside the executable. That is why
the lookup asks Tauri for the resource directory first; without it the application
would search `usr/bin/` and report that it cannot find its own engine.

## What is not here yet

End-to-end automated smoke and UI unit checks exist (`ci/check_desktop_ui.py`,
`node ci/test_desktop_ui.mjs`), while interactive manual testing of the packaged bundle's
install and button flows on clean machines remains limited.

The DIA-NN path is the least exercised part of that. No DIA-NN is installed on the
development machine, so detection, the licence gate, the argument construction and
the Parquet search are unit-tested, and the three-step build has never been run end
to end against a real DIA-NN. What it runs is the command line from `README.md`,
which has been run manually, but that is an argument from equivalence and not a
test.

The vendor-format path covers Thermo `.raw` (887 MB / 236,041 scans converted through
both ThermoRawFileParser and `msconvert` to identical counts), native Bruker diaPASEF `.d`
via `timsrust` (`docs/35_diapasef.md`), and SCIEX ZT Scan DIA mzML files (from SCIEX MS
Data Converter and, since v0.18.1, ProteoWizard `msconvert` `offset_bins`). What is
**not** verified end to end through `msconvert` here is non-diaPASEF Bruker `.d`,
direct SCIEX `.wiff`/`.wiff2`, Agilent `.d` and Waters `.raw` (`--combineIonMobilitySpectra`).

The application's own install and detect paths remain unclicked: the zip download,
extraction (including a path-traversal refusal) and probe are unit-tested, but nobody
has pressed Install.

The download is tested where it can be. Streaming, hashing, digest verification and
the delete-on-mismatch path all run against a loopback HTTP server in the unit
tests, and the pinned URLs, sizes and SHA-256 digests were taken from the real
release assets on 2026-08-30 by downloading and hashing both. What has not run is
the last mile on either platform: the Windows installer hand-off, and the Linux
extract-then-probe. Both are short, and both are untested.
