"""API key node base class for ComfyUI nodes."""


class BaseAPIKeyNode:
    """Single API key node. Outputs the key typed into the widget; the environment
    variable is only read when a request to the provider is built."""

    ENV_VAR_NAME: str = ""
    SERVICE_NAME: str = "API"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "password": True,
                    "tooltip": (
                        f"Your {cls.SERVICE_NAME} API key. "
                        f"Leave blank to use the {cls.ENV_VAR_NAME} environment variable."
                    ),
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("api_key",)
    FUNCTION = "provide_key"
    CATEGORY = "NanoBanana2/Auth"

    def provide_key(self, api_key: str = "") -> tuple:
        return ((api_key or "").strip(),)
