# International H-Boat

Run from the repository root with Blender 4.5 LTS on PATH, once per script
in a fresh background process:

```powershell
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python .\scripts\hboat\hboat.py
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python .\scripts\hboat\assemble.py
```

The first step creates `assets/hboat/hboat.blend`. The second loads that
shell and creates `assets/hboat/International-H-Boat.blend` with Upwind and
Downwind scenes. Neither overwrites existing output. Use a fresh checkout
or move previously generated output aside before rebuilding.

Coordinates are metres from station 5, X starboard, Y forward, Z up from the
design waterline. `A1.2-offsets.csv` preserves manual readings; `drawings.json`
explains the columns and uncertain cells. The hull generator uses its own
interpreted rows, not a direct copy of every reading. `assemble.py` reads the
deck heights and `assembly.json` for dimensions and estimates.

This is a visual game model, not a rigging specification. Source drawings and
photos are not bundled. Check rights to the reference data before redistribution.
