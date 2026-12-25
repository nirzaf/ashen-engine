"""Connect headless OpenGL and FFmpeg to the shared Studio shot loop. quality.py holds the settings."""
from ashen_core.renderer import Renderer
from encode import stream
from .headless import HeadlessStudio
from .quality import CODECS, EXPORT, OPTIONS, feature_report, resolve


class OpenGLStudio(HeadlessStudio):
    name = "ashen-opengl"
    export_options = EXPORT
    models = Renderer.supports_models
    codecs, options, films = CODECS, OPTIONS, True
    supports_figures = True
    custom = "Use ./run.sh shot FILE.py for trusted Python geometry and GLSL hooks. See LINUX.md."
    resolve = staticmethod(resolve)

    def __init__(self):
        super().__init__(Renderer, stream)

    def capabilities(self):
        return dict(feature_report(), models=self.models)

    def guide(self, base):
        guide = super().guide(base)
        guide["model"] = "Import a 3D file locally with ./run.sh agent bring FILE.glb, then use the saved name in a model object or s.model. See MODELS.md."
        guide["quality"] = self.options["quality"]["description"]
        guide["titles"] = "Words on the picture: titles in a film or s.title in a Python shot, in any font on this computer. Use shape text or s.text for solid letters in the scene. See LINUX.md."
        return guide
