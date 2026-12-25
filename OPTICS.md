# Glass, brushed metal and area lights

Glass and metal show what is around them in every preset on a Mac with `ray_tracing`. Run `./run.sh agent capabilities` to check. Use `--lighting reflections` or `gi` for the most exact path through thick or nested glass, on boards, previews and exports alike. See [render quality](STUDIO.md#choosing-render-quality) for preset defaults.

## Try a glass sphere

This command changes the existing gold sphere over water. Look for the distorted horizon through the sphere, a brighter rim and the lamp reflected on the near side.

```sh
./run.sh agent preview start --quality film --patch '{"materials":{"gold":{"color":"#c6eee6","metallic":0,"roughness":0.09,"transmission":0.98,"thickness":0.012}},"light":{"area_position":[-1.5,-1.9,3.2],"area_radius":0.55,"power":9}}'
```

Reuse the returned revision with `./run.sh agent board ID --quality film`. To compare the glass with brushed metal, reuse the revision and patch the same material.

```json
{"materials":{"gold":{"color":"#dfb270","transmission":0,"metallic":0.96,"brush":0.85,"roughness":0.29}}}
```

## Choose a surface

| Material field | What it changes |
| --- | --- |
| `transmission` | 0–1, default 0. A value of 1 gives clear dielectric glass with a reflective rim. Choose a light tint with `color`. A closed mesh with outward normals gives the best refraction. |
| `thickness` | 0–0.255 metres in 1 mm steps. At 0, the traced distance through glass determines absorption. A positive value limits the optical path to the specified wall thickness adjusted for the ray angle. It leaves the actual mesh and its refraction unchanged. |
| `brush` | 0–1, default 0. Stretches highlights and blurs reflections across fine grooves. Start near 0.7 on a metal cylinder. Strokes follow the circumference on upright walls and run horizontally across caps. The pattern uses world coordinates and can slide on translating objects. |

The refraction model uses an index of 1.5. The material color approximates how much light survives a 10 cm path in each color channel. Use light colors for thick solids and deeper tints for thin walls. After entering glass, the shader follows up to five additional glass interfaces, including internal reflections. Smoke and the bulbs of lamps show through glass as they stand in the picture, so any that are out of view or hidden stay out. Nested media, caustics and physically rough transmission are outside this model. Without ray tracing, the view through glass is tinted sky.

Glass lets light through in its own color, in every preset. A clear window leaves sunlight on the floor and a green bottle throws a green shadow. Light passes straight on, so a lens does not gather it. Lower `transmission` for a darker shadow.

Glass, mirrors, water and polished metal show each other as they are. Metal rougher than about 0.1 shows other metal by a softer guess.

## Move a soft light

For most scenes a [lamp](STUDIO.md#lamps) is simpler: up to 64 of them, round, long or aimed, with shadows in every preset. The area light below takes the place of the sun.

Use this patch on a shot at least two seconds long. Distances are in metres. Move the light to suit the subject's height.

```json
{
  "light":{"area_radius":0.32,"power":3,"color":[1,0.82,0.7]},
  "tracks":{"light.area_position":[[0,[-0.9,-1,1.95]],[2,[0.9,-1,1.95]]]}
}
```

A positive `light.area_radius` (up to 100 m) replaces the directional key on surfaces with one circular emitter facing the shading point. The center defaults to the origin. Light falls off with distance. Increase radius to broaden shadows, specular highlights and eye catchlights. Set the radius to 0 to restore directional lighting. Sky and clouds still follow `light.direction`.

Reflections and GI use twelve disk samples per shaded point for direct shadows. An object's `casts_shadow:false` excludes it from those rays. GI adds a diffuse bounce. Raster uses the directional shadow map, so point `light.direction` roughly from the subject toward the lamp. For moving shadows use ray lighting.

Polished metal and mirrors show the clouds and stars above them in every preset on a Mac.

For a pan past thin lines, bright reflections and stars, inspect several adjacent frames at the intended output resolution. The shader filters star cores, grain and grooves according to the size of a pixel on the surface. Use the Film preset for multiple shutter samples and a consistent frame rate on every draw.
