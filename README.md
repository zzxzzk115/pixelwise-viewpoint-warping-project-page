# Pixel-wise Viewpoint Warping for Stereo View Synthesis — project page

Project page of the IEEE TVCG paper *Pixel-wise Viewpoint Warping for Stereo View Synthesis*
(Kexuan Zhang, Markus Billeter, Gordon D. Love, Rafael Kuffner dos Anjos). The implementation is
in [pixelwise-viewpoint-warping-for-stereo-view-synthesis-public](https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public).

The page has three parts:

- **Live demo (WebGPU).** The warp, the inpainting, the mesh-based, iterative and 2×2 splatting
  baselines and the paper's deferred renderer, ported from Slang to WGSL (`src/webgpu/shaders`).
  The target eye is also rendered directly as ground truth. Lateral and center warping, debug
  views (every level of the pull-push pyramid among them), a guided walkthrough of the passes,
  live PSNR, and a per-pass profiler with the frame's render graph.
- **Method explainer.** The four passes animated on a toy image of 24 × 10 pixels, without
  WebGPU (`src/components/PipelineExplainer.tsx`).
- **Static comparison.** Images and scores rendered by the native Vulkan implementation at
  several viewpoints (`scripts/reproduce_quality_table` of the public repository).

The WGSL shaders follow the Slang originals and keep their comments. Where WebGPU cannot do what
the original does (no geometry shaders, no push constants, limited storage-texture formats), the
port differs and the comment says so. The port is for reference only; the public repository is
the implementation.

## Development

```bash
npm install
npm run dev      # http://localhost:4321/pixelwise-viewpoint-warping-project-page/
npm run build    # astro check + static build into dist/
npm run preview  # serves dist/
```

The dev server caches optimized images by URL; after regenerating images, check them with a
fresh `npm run build` and `npm run preview`.

`SITE` and `BASE_PATH` override the site URL and base path. `.github/workflows/astro.yml` deploys
to GitHub Pages on every push to `main`.

## Assets

All inputs come from the public repository, expected as a sibling folder. Download its scenes
first with its `scripts/fetch_assets` (with `-Bistro` for the Bistro).

```bash
npm run build:scene   # Intel Sponza + sculpture -> public/scenes/sponza-study/
npm run build:bistro  # Bistro exterior          -> public/scenes/bistro/
npm run build:sky     # environment map          -> public/scenes/sky/
python scripts/build-results.py ../pixelwise-viewpoint-warping-for-stereo-view-synthesis-public
```

- `scripts/build-scene.mjs` places the models as the paper's scene profiles do, simplifies the
  meshes (meshoptimizer), packs the quantized vertices into one gzip file, converts the textures
  to WebP (DDS decoded by `scripts/lib/dds.mjs`, FBX read by `scripts/lib/fbx.mjs`) and copies the
  LTC tables and camera tracks. Options: `--ratio`, `--statue-ratio`, `--base-size`,
  `--normal-size`, `--statue-size`.
- `scripts/build-sky.mjs` converts `citrus_orchard_puresky_4k.hdr` to a 2048 × 1024 RGB9E5
  texture.
- `scripts/build-results.py` reads `results/viewpoints.json` and the `quality_table.json` of each
  viewpoint (and of its `center/` folder for center warping), and writes a detail crop and a full
  frame of every view as WebP plus `results.json` to `src/assets/results/`.

## Layout

| Path | Content |
| --- | --- |
| `src/paper.mdx` | page text |
| `src/components/WarpDemo.tsx` | demo UI and walkthrough |
| `src/components/PyramidControls.tsx` | pull-push pyramid view: level, pass and thumbnail strip |
| `src/components/PipelineExplainer.tsx` | animated toy example of the four passes |
| `src/components/ResultsViewer.tsx` | static comparison |
| `src/components/ProfilerPanel.tsx` | pass timings and render graph |
| `src/webgpu/renderer.ts` | eye rendering, warp runs, inpainting, metrics, profiling |
| `src/webgpu/gltfScene.ts` | loader and deferred renderer of the converted scenes |
| `src/webgpu/shaders/` | WGSL ports |
| `src/assets/results/` | static comparison images and scores |

## Credits

Built from Roman Hauksson-Neill's
[academic project page template](https://github.com/RomanHauksson/academic-project-astro-template)
(CC BY-SA 4.0). Scenes: Intel Sponza (Intel, CC BY 4.0) with Ehrengrab Johannes Benk by
noe-3d.at (CC0); Amazon Lumberyard Bistro (NVIDIA ORCA, CC BY 4.0); both simplified. Sky:
citrus_orchard_puresky (Poly Haven, CC0).
