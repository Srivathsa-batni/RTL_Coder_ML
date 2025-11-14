import streamlit as st
from inference import RTLGenerator

# Cache the model load for faster repeated use
@st.cache_resource
def load_generator():
    model_path = 'checkpoints/model_epoch3.pt'    # Update if needed
    tokenizer_path = 'rtl_tokenizer.json'         # Update if needed
    generator = RTLGenerator(model_path, tokenizer_path, device='cuda')
    return generator

generator = load_generator()

st.title("RTL Code Generator Chat")

prompt = st.text_area("Enter your natural language prompt here:", height=150)

if st.button("Generate RTL Code"):
    if prompt.strip():
        with st.spinner('Generating...'):
            output_code = generator.generate(prompt)
        st.code(output_code, language='verilog')
    else:
        st.warning("Please enter a prompt to generate RTL code.")
