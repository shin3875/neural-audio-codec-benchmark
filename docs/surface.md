# Surface receiver

Use Windows CMD with administrator access for LibreHardwareMonitor. Connect AC power, select Balanced mode and put the 64-bit libopus DLL on PATH. Prepare [models](models.md) and [records](inputs.md) in `../assets`.

```bat
py -3.11 -m venv ..\codec-measure
call ..\codec-measure\Scripts\activate.bat
python -m pip install -r configs\surface\requirements.txt
set "RX=benchmarks\surface\receiver\run.py"
python "%RX%" plan
python "%RX%" sensor
python "%RX%" functional
python "%RX%" measure
python "%RX%" export --out ..\surface_processed
```

Run `measure` again to resume completed work in `../surface_work`. Use `--session L_fixed` or `--session L_mono52` to run one session.

```sh
python analyze.py --laptop ../surface_processed/laptop.csv --out ../results_surface
```
