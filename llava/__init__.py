# Lazy import to avoid errors when dependencies are not available
try:
    from .model import LlavaLlamaForCausalLM
except ImportError:
    # If import fails, it's OK - modules will be imported when needed
    pass
