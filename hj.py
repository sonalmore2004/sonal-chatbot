import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Initialize the Gemini model
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.7)


# Define the prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

# # Streamlit UI
st.title("Akarsh Chat Bot")

#Session ID (fixed or customizable)
session_id = "chat123"

# Initialize session state for messages and history
if "messages" not in st.session_state:
    st.session_state.messages = []
if "history" not in st.session_state:
    st.session_state.history = ChatMessageHistory()

# Input form
with st.form(key="chat_form", clear_on_submit=True):
    user_input = st.text_input("Type your message:")
    submit = st.form_submit_button("Send")

if submit and user_input:
    # Add user message to history
    st.session_state.history.add_user_message(user_input)

    # Create chat chain
    chat_chain = prompt | llm
    chat_with_memory = RunnableWithMessageHistory(
        chat_chain,
        lambda session_id: st.session_state.history,
        input_messages_key="question",
        history_messages_key="history",
    )

    # Get response
    response = chat_with_memory.invoke(
        {"question": user_input},
        config={"configurable": {"session_id": session_id}}
    )
    bot_reply = response.content

    # Add bot message to history
    st.session_state.history.add_ai_message(bot_reply)

    # Append both user and bot messages to messages
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.messages.append({"role": "bot", "content": bot_reply})

# Display the chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"*You:* {msg['content']}")
    else:
        st.markdown(f"*Bot:* {msg['content']}")