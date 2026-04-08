from collections import OrderedDict
import json

import torch
from transformers import AutoTokenizer, DistilBertModel
import torch.nn as nn
import streamlit as st

device = "cuda" if torch.cuda.is_available() else "cpu"

if "tag_to_index" not in st.session_state:
    with open("tag_to_index.json") as inp:
        st.session_state.tag_to_index = json.loads("".join(inp.readlines()))

if "index_to_tag" not in st.session_state:
    with open("index_to_tag.json") as inp:
        st.session_state.index_to_tag = json.loads("".join(inp.readlines()))

if "tokenizer" not in st.session_state:
    st.session_state.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

if "classifier" not in st.session_state:
    model = DistilBertModel.from_pretrained("distilbert-base-uncased")
    FEATURES = 768
    TARGETS = len(st.session_state.tag_to_index)

    class TransformerBasedClassifier(nn.Module):
        def __init__(self, base_transformer, hidden_size=1024):
            super(TransformerBasedClassifier, self).__init__()
            self.tr = base_transformer
            self.pipeline = nn.Sequential(OrderedDict({
                "linear1": nn.Linear(FEATURES, hidden_size),
                "relu": nn.ReLU(),
                "linear2": nn.Linear(hidden_size, TARGETS),
            }))

        def forward(self, tokens):
            features = self.tr(**tokens).last_hidden_state[:, -1, :]
            return self.pipeline(features)

    st.session_state.classifier = TransformerBasedClassifier(model).to(device)
    st.session_state.classifier.load_state_dict(torch.load("weights.pt", map_location=torch.device(device)))


def answer(text):
    tokens = st.session_state.tokenizer(text, truncation=True, return_tensors='pt')
    for key in tokens:
        tokens[key] = tokens[key].to(device)
    with torch.no_grad():
        prediction = st.session_state.classifier(tokens)[0, :]
    chances = nn.Softmax(dim=-1)(prediction)
    _, indices = torch.sort(chances, descending=True)
    total_chance = 0
    answer = ""
    i = 0
    while total_chance < 0.95:
        index = int(indices[i])
        i += 1
        total_chance += chances[index]
        answer += f"{st.session_state.index_to_tag[str(index)]}: {float(chances[index]) * 100:0.2f}%\n\n"
    return answer

st.title("Abstract to topics")
st.write("Send an abstract and get the article's topics!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Abstract..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    result = answer(prompt)
    st.session_state.messages.append({"role": "assistant", "content": result})
    st.rerun()
