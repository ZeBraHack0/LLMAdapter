# LLMAdapter
A toolchain to parse LLM structures and access model weights .

insert install_my_for_llm() after load_model() to process the model automatically. 

Customize _my_attn_forward() and _my_mlp_forward() functions to design your own LLM computation flow.
