import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.7)

# Prompt Template with history
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

# Streamlit page setup
st.set_page_config(page_title="Sonal Chat Bot", layout="wide")
st.title("🤖 Sonal Chat Bot")

# Session state for chat
if "messages" not in st.session_state:
    st.session_state.messages = []
if "history" not in st.session_state:
    st.session_state.history = ChatMessageHistory()

# Sidebar
with st.sidebar:
    st.title("Chat Menu")
    if st.button("New Chat"):
        st.session_state.messages.clear()
        st.session_state.history.clear()
    if st.button("Clear Chat"):
        st.session_state.messages.clear()
        st.session_state.history.clear()
    st.markdown("---")
    st.info("Type your message below 👇")

# Chat input
user_input = st.chat_input("Type your message...")

if user_input:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.history.add_user_message(user_input)

    # Memory-enabled chain
    chain_with_history = RunnableWithMessageHistory(
        prompt | llm,
        lambda _: st.session_state.history,
        input_messages_key="question",
        history_messages_key="history"
    )

    # Get response
    response = chain_with_history.invoke(
        {"question": user_input},
        config={"configurable": {"session_id": "chat123"}}
    )
    bot_reply = response.content

    # Add bot reply
    st.session_state.messages.append({"role": "bot", "content": bot_reply})
    st.session_state.history.add_ai_message(bot_reply)

# ✅ Show all messages after processing new input
for msg in st.session_state.messages:
    align = "flex-end" if msg["role"] == "user" else "flex-start"
    bg = "#DCF8C6" if msg["role"] == "user" else "#F1F0F0"
    label = "**You:**" if msg["role"] == "user" else "**Bot:**"

    st.markdown(
        f"""
        <div style='display: flex; justify-content: {align}; margin: 8px 0;'>
            <div style='background: {bg}; padding: 10px 15px; border-radius: 12px; max-width: 70%;'>
                {label}<br>{msg["content"]}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
