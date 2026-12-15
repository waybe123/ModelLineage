# ModelLineage

Experiment lineage ledger · Local research preview

![Application Screenshot](docs/images/screenshot.png)

## Windows quick start
From the project directory in a Python 3.12 environment

```powershell
python -m pip install .
modellineage benchmark
modellineage gui
```

Open http://127.0.0.1:8765. Use a dedicated working directory. Runs replace demo outputs there. Input fields accept JSON values.

## SDK and commands

`import modellineage as lab` then `lab.run(**lab.defaults)`. Each command accepts keyword arguments via `--config` as a JSON object. Run benchmark first.

- `modellineage init` calls `lab.init()`
- `modellineage snapshot` calls `lab.Store().snapshot(**kwargs)`
- `modellineage register` calls `lab.Store().register(**kwargs)`
- `modellineage log` calls `lab.Store().add(**kwargs)`
- `modellineage compare` calls `lab.Store().compare(**kwargs)`
- `modellineage lineage` calls `lab.Store().lineage(**kwargs)`
- `modellineage verify` calls `lab.Store().verify(**kwargs)`
- `modellineage reproduce` calls `lab.reproduce(run)`
- `modellineage storage` calls `lab.storage()`
- `modellineage gc` calls `lab.Store().preview(**kwargs)`

## Experiment and limitations
Digits split by row at 1400. Deterministic decision trees. Accuracy tolerance 1e-9. Run reproduction reads pinned data in the demo store. GC preview only. Logical and allocated sizes cover blobs only. No automatic environment recreation, alias manager or general training integrations. Use only trusted paths and credential-free metadata.

## Install the preview wheel

    python -m pip install https://raw.githubusercontent.com/waybe123/ModelLineage/main/dist/modellineage-0.1.0-py3-none-any.whl

## Verification

The included report.json records a local Windows run. Time includes setup and output writing. GPU memory measures peak PyTorch allocations. Training uses CPU. Device comparisons cover inference where available. For core tests install pytest and run python -m pytest tests. For the separate Windows UI test install playwright and Edge, then run python -m pytest smoke_test.py with the package installed and port 8765 free. The GUI runs the bundled experiment and exports its JSON. Detailed workflows use the SDK.

