# Patch Prototype

Skin photo -> dark-spot (pigment) map -> dose map -> halftone print file.

- **Live page:** https://fanfloyd1977.github.io/patch-prototype/
- **Backup of the first version (built-in only):** https://fanfloyd1977.github.io/patch-prototype/v1.html
- `patch_prototype.py` - original Python version

## Two ways to calculate
1. **Built-in** - fast JavaScript port of the script; runs fully offline, photos never leave the browser.
2. **Upload .py** (top right of the page) - runs your own Python script in the browser using
   [Pyodide](https://pyodide.org) (self-hosted in `pyodide/`, about 50 MB, loaded on first use).
   - Available packages: numpy, scipy, scikit-image, pillow, matplotlib
   - The script gets the photo as its first argument and `--out <folder>`; page settings are passed
     as the same options as `patch_prototype.py` (only options the script mentions are passed)
   - Keep writing `preview.png`, `print_file.png` and `report.json` into the output folder - the page shows these
   - If it fails, the error is shown with a "Back to built-in" button
   - The uploaded .py is remembered in your own browser, so it stays after a refresh.
     Only the latest upload is kept (a new upload replaces the old one).
     "Back to built-in" returns to the original calculation and forgets the .py.
     The script is never sent to GitHub or anywhere else.

**Research prototype only. Not for clinical or consumer use.** Dose values use a placeholder calibration and must be replaced with measured data.

`pyodide/` contains an unmodified copy of Pyodide 314.0.8 and its packages (Pyodide is MPL-2.0; each package keeps its own license).
