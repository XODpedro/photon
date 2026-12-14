# photon

A physically based **Monte Carlo path tracer** written from scratch in a single file of modern C++17. No dependencies, no graphics APIs: just maths, rays and threads.

![Cornell box rendered with photon](render.png)

<sub>700 × 700 · 512 samples per pixel · 2 threads · ~200 s</sub>

## Features

| Area | What's implemented |
|---|---|
| **Light transport** | Unidirectional path tracing, Russian roulette termination, **next-event estimation** (explicit area-light sampling with shadow rays) |
| **Materials** | Lambertian diffuse, metal with roughness, dielectric glass (Snell + Schlick Fresnel, total internal reflection), emissive area lights |
| **Geometry** | Spheres and triangles (Möller–Trumbore), quads and rotated boxes built from triangles |
| **Acceleration** | **BVH** built with a binned **Surface Area Heuristic**, flattened into an array and traversed with an explicit stack |
| **Camera** | Thin-lens model with aperture and focus distance (depth of field) |
| **Performance** | Tile-based multithreaded renderer (`std::thread` + atomic work queue), SplitMix64 per-tile RNG, firefly clamp |
| **Output** | ACES filmic tone mapping, gamma 2.2, binary PPM |

## Build and run

```bash
g++ -std=c++17 -O3 -march=native -pthread main.cpp -o photon
./photon 700 512 render.ppm      # width, samples per pixel, output file
```

Convert the PPM with any image tool, e.g. `magick render.ppm render.png`.

## How it works

```
for each tile (claimed atomically by a worker thread)
  for each pixel, for each sample
    ray = camera.ray(jittered pixel, random point on lens)
    loop bounces:
      hit = BVH.intersect(ray)
      diffuse  -> add direct light (sample point on light, shadow ray)
                  continue along cosine-weighted direction
      metal    -> mirror reflection + roughness fuzz
      glass    -> reflect or refract (Fresnel decides)
      light    -> add emission (only if not already counted by NEE)
      after 4 bounces: Russian roulette
```

### Next-event estimation

A Cornell box has a small light, so random bounces rarely hit it and the image is mostly noise. At every diffuse hit, photon samples a point on the light directly and converts the area pdf to solid angle:

$$
L_\text{direct} = L_e \cdot \frac{\rho}{\pi} \cdot \frac{\cos\theta_s \, \cos\theta_l}{r^2} \cdot A
$$

Emission found by the next random bounce is then skipped, so light is never counted twice.

### BVH with SAH

Primitives are put into 12 bins along each axis. Every split position is scored with

$$
C = C_\text{trav} + \frac{A_L N_L + A_R N_R}{A_\text{parent}}
$$

and the cheapest split wins. If no split beats a leaf, the node stays a leaf.

## Possible next steps

- [ ] Multiple importance sampling (MIS) between BSDF and light sampling
- [ ] OBJ mesh loading
- [ ] Image textures and normal maps
- [ ] Progressive preview window

## License

MIT
