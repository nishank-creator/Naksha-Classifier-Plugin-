# Naksha

LiDAR point cloud classification plugin for the Naksha application. It classifies LAS/LAZ clouds using the class names and colours of your PTC file.

## Features

| Pass | What it does |
| --- | --- |
| Low Points / Below Surface | Finds isolated points and points under the terrain |
| Ground | Semi-Global Filtering (Hu et al. 2015) or progressive TIN densification, with presets |
| Buildings | Planar roof detection, multi-plane completion, roof gap recovery and false-positive rejection |
| Vegetation | Low, medium and high bands by height above ground, rejecting points on roofs |
| Wires | Powerline and generic wires, with span-based catenary refinement |
| Poles | Geometric detection or pole library matching |
| Towers | Lattice transmission tower detection |

Other behaviour:

- Runs on the open cloud or on selected PRJ block files. PRJ results are written to `Naksha_Classified/` beside each block, and the original files stay unchanged.
- Uses all CPU cores, with native C++/OpenMP kernels and a NumPy/SciPy fallback for some steps.

## Requirements

- The Naksha application (the plugin does not run on its own)
- `numpy`, `scipy`, `laspy` and `PySide6` in Naksha's Python environment
- `numba` is optional and recommended. Without it, ground classification is slower and weaker.
- Windows x64 for the included native DLL

## Install

1. Download [`Naksha.zip`](#download). Do not unzip it.

2. In Naksha, open **Plugins > Manager > Install from ZIP** and select `Naksha.zip`.
3. Open **Plugins > Naksha**.

## Usage

1. Open one or more LAS/LAZ files together and choose **Entire loaded cloud**. Use **Selected fences** to restrict edits. For separate classified copies choose **PRJ block files**.
2. Apply your PTC file so that the classes are listed.
3. Tick the passes you want and set the source and destination classes.
4. Run, then check the result on a small area before processing production data.

**Selected fences:** click **Pick in view (hover + click)**, hover over a fence in the top view to highlight it and click to select it. Only the area around the fences is loaded, and only points inside them are changed.

**Ground gaps:** **Fill gaps up to (m)** (default 0.30) also classifies source-class points this close above the finished ground surface. Use 0.10 to take less low vegetation, or 0 to turn it off. Tick only the source classes that may become ground.

**GPU:** the ground gap fill uses an NVIDIA GPU automatically when PyTorch can use it, and the CPU otherwise. The other ground steps run on the CPU. To check a PC, run `python gpu_check.py` in the `naksha` folder with Naksha's Python.

For large or bundled power lines, set **Line type** on the Wires tab to **Transmission**. It widens the wire spacing and tolerance, so check the result near trees.

## Rebuilding the native library

`naksha/naksha_refine_native.dll` is prebuilt. To rebuild it, install Visual Studio 2022 Build Tools (MSVC) and run:

```
python naksha/build_native.py
```

## Configuration

Environment variables:

| Variable | Effect |
| --- | --- |
| `NAKSHA_PLUGIN_CPU_THREADS` | Exact CPU thread count |
| `NAKSHA_PLUGIN_CPU_PERCENT` | Share of logical CPUs used for threads (1-100, default 80) |
| `NAKSHA_PLUGIN_NO_GPU=1` | Disable GPU use |
| `NAKSHA_PLUGIN_NO_NUMBA=1` | Disable numba |
| `NAKSHA_PLUGIN_GROUND_MATCH=0` | Use the looser ground settings from before 1.12.0 |

## Limitations

- Metre coordinates are assumed.
- PRJ mode processes one block at a time, so objects cut by a block edge are judged from the part inside the block.
- Standalone pole detection is experimental.
- Tower detection has been verified on synthetic lattice towers only.

## Releasing a new version

1. Change the plugin code in `naksha/`.
2. Raise `version` in `naksha/manifest.json`.
3. Push to `main`. GitHub builds `Naksha.zip` and publishes it as the latest release.

If the version is unchanged, the ZIP in the existing release is replaced. Rebuild the native library first if you changed `native_refine.cpp`.

To build the ZIP on your own machine instead, run `python naksha/build_zip.py`.

## Download

[![Download latest Naksha plugin](https://img.shields.io/badge/Download-Latest%20Naksha.zip-2ea44f?style=for-the-badge&logo=github)](https://github.com/nishank-creator/Naksha-Classifier-Plugin-/releases/latest/download/Naksha.zip)

[All versions](https://github.com/nishank-creator/Naksha-Classifier-Plugin-/releases)


## Loaded collections

In 1.14.1 the plugin uses the host collection directory to map each source point to its native node. It checks source files and routing before classification and processes files individually. Geometry is evaluated per file, so features spanning a file boundary may be incomplete. The staged edits are applied together with one Undo entry. Cancellation before applying discards all staged edits. Save in Naksha to retain changes. The PRJ copy workflow remains separate.
