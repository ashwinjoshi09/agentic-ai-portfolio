import streamlit as st
from multi_step_agent import search_knowledge_base, check_existing_ticket, generate_response

st.set_page_config(page_title="Oracle EBS Support Agent", page_icon="🛠️")
st.title("🛠️ Oracle EBS Multi-Step Support Agent")
st.write("Describe an issue below. The agent will search the knowledge base, check for related tickets, and draft a response or escalation.")

issue_description = st.text_area("Describe the issue:", height=100)
ticket_id = st.text_input("Related ticket ID (optional):")

if st.button("Process Issue"):
    if not issue_description.strip():
        st.warning("Please describe an issue first.")
    else:
        with st.spinner("Searching knowledge base..."):
            kb_chunks, kb_sources, kb_distances = search_knowledge_base(issue_description)

        st.subheader("Step 1: Knowledge Base Search")
        st.write(f"Top match: **{kb_sources[0]}** (distance: {kb_distances[0]:.3f})")

        ticket_info = None
        if ticket_id.strip():
            with st.spinner("Checking ticket..."):
                ticket_info = check_existing_ticket(ticket_id.strip())
            st.subheader("Step 2: Ticket Lookup")
            st.json(ticket_info)

        with st.spinner("Generating response..."):
            response_text, was_fix_found = generate_response(
                issue_description, kb_chunks, kb_sources, kb_distances, ticket_info
            )

        st.subheader("Step 3: Agent Response")
        if was_fix_found:
            st.success("✅ Fix found — reply drafted")
        else:
            st.error("⚠️ No confident fix found — escalation drafted")

        st.markdown(response_text)