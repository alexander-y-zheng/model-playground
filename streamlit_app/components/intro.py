"""The "what this model does" box at the top of each model page.
Owner: C (docs/PROJECT_PLAN.md, Section 6)."""

import streamlit as st


def model_intro(title: str, explanation: str, try_this: list[str]) -> None:
    """Bordered box with a short explanation and 2-3 "Try this" prompts.

    title: the model name, e.g. "Decision Tree"
    explanation: 2-4 sentences of markdown on how the model makes predictions
    try_this: experiments for the student, e.g. ["Set max_depth = 20: ..."]
    """
    with st.container(border=True):
        st.markdown(f"#### How {title} works")
        st.markdown(explanation)
        if try_this:
            st.markdown("**🔬 Try this**")
            st.markdown("\n".join(f"- {prompt}" for prompt in try_this))
