// Ashen -> Filament prototype renderer (experimental, evaluation only).
//
// Draws a glTF/GLB file that `./run.sh agent export` wrote, with the sun and
// sky of the Ashen scene passed on the command line, through Google Filament
// with no window: a headless swap chain on EGL (OpenGL) or Vulkan. Each output
// frame can average several subframes at different animation times and
// sub-pixel offsets, which stands in for Ashen's shutter and jitter.
//
// Writes binary PPM files (8-bit sRGB after Filament's tone mapping) and one
// JSON line of timings on stdout. tools/filament/render.py drives it.

#include <filament/Camera.h>
#include <filament/ColorGrading.h>
#include <filament/Engine.h>
#include <filament/IndirectLight.h>
#include <filament/LightManager.h>
#include <filament/Material.h>
#include <filament/MaterialInstance.h>
#include <filament/RenderableManager.h>
#include <filament/Options.h>
#include <filament/Renderer.h>
#include <filament/Scene.h>
#include <filament/Skybox.h>
#include <filament/SwapChain.h>
#include <filament/Texture.h>
#include <filament/ToneMapper.h>
#include <filament/TransformManager.h>
#include <filament/View.h>
#include <filament/Viewport.h>

#include <filament-iblprefilter/IBLPrefilterContext.h>

#include <gltfio/Animator.h>
#include <gltfio/AssetLoader.h>
#include <gltfio/FilamentAsset.h>
#include <gltfio/FilamentInstance.h>
#include <gltfio/ResourceLoader.h>
#include <gltfio/TextureProvider.h>
#include <gltfio/materials/uberarchive.h>

#include <utils/EntityManager.h>
#include <utils/NameComponentManager.h>

#include <math/mat4.h>
#include <math/half.h>
#include <math/vec3.h>
#include <math/vec4.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace filament;
using namespace filament::math;
using namespace filament::gltfio;
using Clock = std::chrono::steady_clock;

namespace {

struct Options {
    std::string glb, out = "frame", backend = "opengl", tonemap = "aces", shadows = "pcf";
    int width = 640, height = 360, subframes = 1, msaa = 4, shadowMap = 2048, cascades = 4, settle = 0;
    double time = 0, shutter = 0, fps = 60, frames = 1;     // shutter in degrees
    float3 sun = {0, -1, 0}, sunColor = {1, 0.86f, 0.67f}, horizon = {0.62f, 0.69f, 0.68f},
           zenith = {0.10f, 0.23f, 0.36f}, ambientLow = {.50f, .43f, .39f}, ambientHigh = {.81f, .94f, 1.13f};
    float sunLux = 6.283f, ambient = 0.39f, fov = 40, nearPlane = 0.05f, farPlane = 1000, fog = 0;
    float sunDisk = 0.27f;          // degrees
    float shadowFar = 60;           // metres covered by the sun's shadow cascades
    bool ssao = false, bloom = false, ssr = false, taa = false, fxaa = false, skybox = true;
};

float3 parse3(const char* s) {
    float3 v{};
    std::sscanf(s, "%f,%f,%f", &v.x, &v.y, &v.z);
    return v;
}

[[noreturn]] void usage(const char* what) {
    std::fprintf(stderr, "ashen_filament: %s\n", what);
    std::exit(2);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { if (i + 1 >= argc) usage(("missing value for " + a).c_str()); return argv[++i]; };
        if (a == "--glb") o.glb = next();
        else if (a == "--out") o.out = next();
        else if (a == "--backend") o.backend = next();
        else if (a == "--size") { if (std::sscanf(next(), "%dx%d", &o.width, &o.height) != 2) usage("--size WxH"); }
        else if (a == "--time") o.time = std::atof(next());
        else if (a == "--frames") o.frames = std::atof(next());
        else if (a == "--fps") o.fps = std::atof(next());
        else if (a == "--subframes") o.subframes = std::max(1, std::atoi(next()));
        else if (a == "--shutter") o.shutter = std::atof(next());
        else if (a == "--msaa") o.msaa = std::atoi(next());
        else if (a == "--settle") o.settle = std::atoi(next());
        else if (a == "--sun") o.sun = parse3(next());
        else if (a == "--sun-color") o.sunColor = parse3(next());
        else if (a == "--sun-lux") o.sunLux = std::atof(next());
        else if (a == "--sun-disk") o.sunDisk = std::atof(next());
        else if (a == "--horizon") o.horizon = parse3(next());
        else if (a == "--zenith") o.zenith = parse3(next());
        else if (a == "--ambient") o.ambient = std::atof(next());
        else if (a == "--fov") o.fov = std::atof(next());
        else if (a == "--near") o.nearPlane = std::atof(next());
        else if (a == "--fog") o.fog = std::atof(next());
        else if (a == "--tonemap") o.tonemap = next();
        else if (a == "--shadows") o.shadows = next();
        else if (a == "--shadow-map") o.shadowMap = std::atoi(next());
        else if (a == "--shadow-far") o.shadowFar = std::atof(next());
        else if (a == "--ssao") o.ssao = true;
        else if (a == "--bloom") o.bloom = true;
        else if (a == "--ssr") o.ssr = true;
        else if (a == "--taa") o.taa = true;
        else if (a == "--fxaa") o.fxaa = true;
        else if (a == "--no-skybox") o.skybox = false;
        else usage(("unknown option " + a).c_str());
    }
    if (o.glb.empty()) usage("--glb FILE is required");
    return o;
}

std::vector<uint8_t> slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) usage(("cannot read " + path).c_str());
    return {std::istreambuf_iterator<char>(in), {}};
}

float srgbToLinear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }
float linearToSrgb(float c) {
    c = std::min(std::max(c, 0.0f), 1.0f);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

// Ashen's sky (linux/core.glsl, coreLinear(mix(horizon, zenith, pow(saturate(z), .58))))
// in glTF axes (y up), with the sun's disk, as an equirectangular RGBA16F picture.
Texture* makeSky(Engine& engine, Options const& o, float3 toSun) {
    const int w = 1024, h = 512;
    auto* pixels = new std::vector<half4>(size_t(w) * h, half4(0.0f));
    float const cosDisk = std::cos(o.sunDisk * float(M_PI) / 180.0f);
    for (int y = 0; y < h; ++y) {
        float const theta = (float(y) + 0.5f) / h * float(M_PI);
        for (int x = 0; x < w; ++x) {
            float const phi = (float(x) + 0.5f) / w * 2.0f * float(M_PI);
            float3 d = {std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi)};
            float t = std::pow(std::max(d.y, 0.0f), 0.58f);
            float3 c = o.horizon * (1 - t) + o.zenith * t;
            c = {std::pow(std::max(c.x, 0.f), 2.2f), std::pow(std::max(c.y, 0.f), 2.2f), std::pow(std::max(c.z, 0.f), 2.2f)};
            if (o.sunLux > 0 && dot(d, toSun) > cosDisk) c += o.sunColor * 40.0f;
            (*pixels)[size_t(y) * w + x] = half4(c, 1.0f);
        }
    }
    Texture* tex = Texture::Builder().width(w).height(h).levels(0xff)
            .format(Texture::InternalFormat::RGBA16F)
            .usage(Texture::Usage::SAMPLEABLE | Texture::Usage::COLOR_ATTACHMENT | Texture::Usage::UPLOADABLE | Texture::Usage::GEN_MIPMAPPABLE)
            .build(engine);
    tex->setImage(engine, 0, Texture::PixelBufferDescriptor(pixels->data(), pixels->size() * sizeof(half4),
            Texture::Format::RGBA, Texture::Type::HALF,
            [](void*, size_t, void* user) { delete static_cast<std::vector<half4>*>(user); }, pixels));
    tex->generateMipmaps(engine);
    return tex;
}

// Ashen's Film finish (linux/core.glsl, coreGrade without ASHEN_ACES): shadows stay as they
// are, bright colours bend toward white past 0.34, then a 2.2 power. Filament encodes its output
// with the sRGB curve, so the result is handed back in sRGB-linear terms of that 2.2 picture.
struct AshenFilmToneMapper final : public ToneMapper {
    float3 operator()(float3 c) const noexcept override {
        c = clamp(c, 0.0f, 4096.0f);
        float const peak = std::max(c.r, std::max(c.g, c.b));
        float3 const over = max(c - 0.34f, float3(0.0f));
        float3 const shoulder = min(c, float3(0.34f)) + 0.66f * over / (over + 0.66f);
        float const x = std::max(0.0f, peak - 0.34f);
        float3 const hue = c * ((0.34f + 0.66f * x / (x + 0.66f)) / std::max(peak, 0.34f));
        float const t = std::min(std::max((peak - 1.5f) / 4.5f, 0.0f), 1.0f);
        float const w = 0.35f * (1.0f - t * t * (3.0f - 2.0f * t));
        float3 const y = shoulder * (1.0f - w) + hue * w;
        float3 out;
        for (int i = 0; i < 3; ++i) out[i] = srgbToLinear(std::pow(std::min(std::max(y[i], 0.0f), 1.0f), 1.0f / 2.2f));
        return out;
    }
};

ToneMapper* makeToneMapper(std::string const& name) {
    if (name == "ashen") return new AshenFilmToneMapper();
    if (name == "aces") return new ACESToneMapper();
    if (name == "aces-legacy") return new ACESLegacyToneMapper();
    if (name == "filmic") return new FilmicToneMapper();
    if (name == "agx") return new AgxToneMapper();
    if (name == "neutral") return new PBRNeutralToneMapper();
    if (name == "linear") return new LinearToneMapper();
    usage("--tonemap ashen|aces|aces-legacy|filmic|agx|neutral|linear");
}

double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

}  // namespace

int main(int argc, char** argv) {
    Options const o = parse(argc, argv);
    auto const begun = Clock::now();

    Engine::Backend backend = o.backend == "vulkan" ? Engine::Backend::VULKAN : Engine::Backend::OPENGL;
    Engine* engine = Engine::Builder().backend(backend).featureLevel(backend::FeatureLevel::FEATURE_LEVEL_3).build();
    if (!engine) usage("could not start the Filament engine for this backend");
    SwapChain* swap = engine->createSwapChain(o.width, o.height, SwapChain::CONFIG_READABLE);
    Renderer* renderer = engine->createRenderer();
    Scene* scene = engine->createScene();
    View* view = engine->createView();
    view->setScene(scene);
    view->setViewport({0, 0, uint32_t(o.width), uint32_t(o.height)});
    renderer->setClearOptions({.clearColor = {0, 0, 0, 1}, .clear = true, .discard = true});

    // Asset.
    auto* names = new utils::NameComponentManager(utils::EntityManager::get());
    MaterialProvider* materials = createUbershaderProvider(engine, UBERARCHIVE_DEFAULT_DATA, UBERARCHIVE_DEFAULT_SIZE);
    AssetLoader* loader = AssetLoader::create({engine, materials, names});
    std::vector<uint8_t> bytes = slurp(o.glb);
    FilamentAsset* asset = loader->createAsset(bytes.data(), uint32_t(bytes.size()));
    if (!asset) usage("Filament could not read the glTF file");
    auto* resources = new ResourceLoader({.engine = engine, .normalizeSkinningWeights = true});
    TextureProvider* stb = createStbProvider(engine);
    resources->addTextureProvider("image/png", stb);
    resources->addTextureProvider("image/jpeg", stb);
    if (!resources->loadResources(asset)) usage("Filament could not load the glTF resources");
    FilamentInstance* instance = asset->getInstance();
    asset->releaseSourceData();
    scene->addEntities(asset->getEntities(), asset->getEntityCount());
    // gltfio 1.82.0 applies KHR_materials_emissive_strength twice: AssetLoader.cpp multiplies
    // emissiveFactor by it and also sets the ubershader's emissiveStrength, which multiplies again
    // (libs/gltfio/materials/base.mat.in). Undo the second one so glow is strength x colour.
    {
        auto& rcm = engine->getRenderableManager();
        for (size_t i = 0; i < asset->getRenderableEntityCount(); ++i) {
            auto ri = rcm.getInstance(asset->getRenderableEntities()[i]);
            for (size_t k = 0; k < rcm.getPrimitiveCount(ri); ++k) {
                MaterialInstance* mi = rcm.getMaterialInstanceAt(ri, k);
                if (mi->getMaterial()->hasParameter("emissiveStrength")) mi->setParameter("emissiveStrength", 1.0f);
            }
        }
    }
    Animator* animator = instance->getAnimator();

    // Sun. Ashen gives the way to the sun; Filament wants the way the light travels.
    float3 const toSun = normalize(o.sun);
    utils::Entity sun = utils::EntityManager::get().create();
    LightManager::ShadowOptions shadow;
    shadow.mapSize = uint32_t(o.shadowMap);
    shadow.shadowCascades = uint8_t(o.cascades);
    shadow.stable = true;
    shadow.shadowFar = o.shadowFar;          // cascades over the near part of the scene, not the whole far plane
    shadow.screenSpaceContactShadows = o.ssao;
    LightManager::Builder(LightManager::Type::SUN)
            .direction(-toSun)
            .color(o.sunColor)
            .intensity(o.sunLux)
            .sunAngularRadius(std::max(0.25f, o.sunDisk))
            .castShadows(o.sunLux > 0)
            .shadowOptions(shadow)
            .build(*engine, sun);
    scene->addEntity(sun);

    // Sky: Ashen's gradient for reflections and the background; its fixed ambient
    // hemisphere (core.glsl `sky` in the surface shader) for diffuse light, as SH.
    auto const iblBegun = Clock::now();
    Texture* equirect = makeSky(*engine, o, toSun);
    Texture* cube = nullptr;
    Texture* reflections = nullptr;
    {   // The prefilter objects own GPU resources and must go before the engine does.
        IBLPrefilterContext context(*engine);
        IBLPrefilterContext::EquirectangularToCubemap toCube(context);
        cube = toCube(equirect);
        IBLPrefilterContext::SpecularFilter specular(context);
        reflections = specular(cube);
    }
    float3 const low = o.ambientLow * o.ambient, high = o.ambientHigh * o.ambient;
    float3 sh[9] = {};
    sh[0] = (low + high) * 0.5f;      // Filament's SH carry the basis constants: E(n)/pi = sh0 + sh1*n.y + ...
    sh[1] = (high - low) * 0.5f;
    IndirectLight* ibl = IndirectLight::Builder().reflections(reflections).irradiance(3, sh).intensity(1.0f).build(*engine);
    scene->setIndirectLight(ibl);
    Skybox* sky = o.skybox ? Skybox::Builder().environment(cube).showSun(false).build(*engine) : nullptr;
    if (sky) scene->setSkybox(sky);
    double const iblSeconds = seconds(iblBegun, Clock::now());

    // Camera from the file, with Ashen's field of view.
    Camera* camera = nullptr;
    utils::Entity cameraEntity;
    if (asset->getCameraEntityCount() > 0) {
        cameraEntity = asset->getCameraEntities()[0];
        camera = engine->getCameraComponent(cameraEntity);
    }
    if (!camera) usage("the glTF file has no camera");
    camera->setScaling({1.0, 1.0});      // gltfio folds the file's aspect ratio into the scaling
    camera->setProjection(o.fov, double(o.width) / o.height, o.nearPlane, o.farPlane, Camera::Fov::VERTICAL);
    camera->setExposure(1.0f, 1.2f, 100.0f);      // exposure 1: one lux of sun on white paint shows as 1/pi
    view->setCamera(camera);

    // Look.
    ColorGrading* grading = nullptr;
    {
        ToneMapper* tm = makeToneMapper(o.tonemap);
        grading = ColorGrading::Builder().quality(ColorGrading::QualityLevel::ULTRA).toneMapper(tm).build(*engine);
        delete tm;
    }
    view->setColorGrading(grading);
    view->setPostProcessingEnabled(true);
    view->setAntiAliasing(o.fxaa ? AntiAliasing::FXAA : AntiAliasing::NONE);
    view->setMultiSampleAntiAliasingOptions({.enabled = o.msaa > 1, .sampleCount = uint8_t(std::max(1, o.msaa))});
    view->setTemporalAntiAliasingOptions({.enabled = o.taa});
    view->setAmbientOcclusionOptions({.enabled = o.ssao});
    view->setBloomOptions({.enabled = o.bloom});
    view->setScreenSpaceReflectionsOptions({.enabled = o.ssr});
    view->setShadowType(o.shadows == "vsm" ? ShadowType::VSM : o.shadows == "pcss" ? ShadowType::PCSS
                      : o.shadows == "dpcf" ? ShadowType::DPCF : ShadowType::PCF);
    if (o.fog > 0) {
        View::FogOptions fog;
        fog.density = o.fog;
        fog.heightFalloff = 0.0001f;   // Ashen's fog does not thin with height
        fog.color = {std::pow(o.horizon.x, 2.2f), std::pow(o.horizon.y, 2.2f), std::pow(o.horizon.z, 2.2f)};
        fog.enabled = true;
        view->setFogOptions(fog);
    }
    view->setDithering(Dithering::TEMPORAL);

    auto& tcm = engine->getTransformManager();
    auto pose = [&](double t) {
        if (animator) {
            for (size_t k = 0; k < animator->getAnimationCount(); ++k) animator->applyAnimation(k, float(t));
            animator->updateBoneMatrices();
        }
        // The camera node may be animated; its world matrix is its model matrix.
        camera->setModelMatrix(tcm.getWorldTransform(tcm.getInstance(cameraEntity)));
    };

    size_t const count = size_t(o.width) * o.height;
    std::vector<uint8_t> grab(count * 4);
    std::vector<float> sum(count * 3);
    double drawSeconds = 0;
    int drawn = 0;
    auto drawOne = [&]() {
        auto const a = Clock::now();
        // A frame is read back once Filament has finished it.
        while (!renderer->beginFrame(swap)) {}
        renderer->render(view);
        bool ready = false;
        renderer->readPixels(0, 0, o.width, o.height,
                Texture::PixelBufferDescriptor(grab.data(), grab.size(), Texture::Format::RGBA, Texture::Type::UBYTE,
                        [](void*, size_t, void* user) { *static_cast<bool*>(user) = true; }, &ready));
        renderer->endFrame();
        engine->flushAndWait();
        if (!ready) usage("Filament did not return the frame");
        drawSeconds += seconds(a, Clock::now());
        ++drawn;
    };

    int const total = std::max(1, int(std::lround(o.frames)));
    double const shutterSeconds = o.shutter / 360.0 / o.fps;
    for (int f = 0; f < total; ++f) {
        std::fill(sum.begin(), sum.end(), 0.0f);
        double const t0 = o.time + f / o.fps;
        for (int s = 0; s < o.subframes; ++s) {
            double const at = o.subframes > 1 ? t0 + shutterSeconds * ((s + 0.5) / o.subframes - 0.5) : t0;
            pose(at);
            // Sub-pixel offsets (R2 sequence) between subframes, as Ashen's jitter.
            double jx = 0, jy = 0;
            if (o.subframes > 1) {
                jx = std::fmod(0.5 + s * 0.7548776662, 1.0) - 0.5;
                jy = std::fmod(0.5 + s * 0.5698402910, 1.0) - 0.5;
            }
            camera->setShift({2.0 * jx / o.width, 2.0 * jy / o.height});
            for (int k = 0; k <= (s == 0 ? o.settle : 0); ++k) drawOne();
            for (size_t i = 0; i < count; ++i)
                for (int c = 0; c < 3; ++c) sum[i * 3 + c] += srgbToLinear(grab[i * 4 + c] / 255.0f);
        }
        // A headless swap chain on EGL and Vulkan hands rows back top-down here (checked against Ashen's frames).
        char path[1024];
        std::snprintf(path, sizeof path, "%s%04d.ppm", o.out.c_str(), f);
        FILE* out = std::fopen(path, "wb");
        if (!out) usage("cannot write the frame");
        std::fprintf(out, "P6\n%d %d\n255\n", o.width, o.height);
        std::vector<uint8_t> row(size_t(o.width) * 3);
        for (int y = 0; y < o.height; ++y) {
            for (int x = 0; x < o.width; ++x)
                for (int c = 0; c < 3; ++c)
                    row[size_t(x) * 3 + c] = uint8_t(std::lround(255.0f *
                            linearToSrgb(sum[(size_t(y) * o.width + x) * 3 + c] / o.subframes)));
            std::fwrite(row.data(), 1, row.size(), out);
        }
        std::fclose(out);
    }

    std::printf("{\"backend\": \"%s\", \"frames\": %d, \"draws\": %d, \"draw_seconds\": %.4f, "
                "\"seconds_per_draw\": %.4f, \"ibl_seconds\": %.4f, \"total_seconds\": %.4f}\n",
            o.backend.c_str(), total, drawn, drawSeconds, drawSeconds / std::max(1, drawn), iblSeconds,
            seconds(begun, Clock::now()));
    std::fflush(stdout);

    engine->destroy(ibl);
    if (sky) engine->destroy(sky);
    engine->destroy(reflections);
    engine->destroy(cube);
    engine->destroy(equirect);
    engine->destroy(grading);
    engine->destroy(sun);
    resources->evictResourceData();
    delete resources;
    scene->removeEntities(asset->getEntities(), asset->getEntityCount());
    loader->destroyAsset(asset);
    materials->destroyMaterials();
    delete materials;
    delete stb;
    AssetLoader::destroy(&loader);
    delete names;
    engine->destroy(view);
    engine->destroy(scene);
    engine->destroy(renderer);
    engine->destroy(swap);
    Engine::destroy(&engine);
    return 0;
}
