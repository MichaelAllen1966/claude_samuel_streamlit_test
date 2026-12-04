"""Plain English summary: what the SAMueL-3 project and each page of the app
are for, written for readers without a statistics or data science background.

Kept short on purpose: one overview, then a few sentences per page saying what
question it answers, how, and the main caution. The page sections come from
app_utils/plain_english.py, the same text as the summary box at the top of each
page, so the two never disagree.
"""

import streamlit as st

from app_utils.plain_english import summaries, summary_markdown

st.title("Plain English summary")

st.header("The project")
st.markdown(
    """
Stroke care varies between hospitals. Some hospitals give clot-dissolving
treatment (**thrombolysis**) to more of their patients than others, some treat
patients faster, and access to clot removal (**thrombectomy**) depends partly on
where a patient first arrives.

**SAMueL-3** (Stroke Audit Machine Learning) uses information that every stroke
team in England and Wales sends to the national stroke audit (SSNAP) to ask:

- How do stroke teams differ in their patients, treatment and outcomes?
- Would teams make the same treatment decision for the same patient?
- How much does treatment, and treating sooner, change a patient's outcome?
- Which changes to the emergency pathway would help the most patients?

The app shows the answers for clinicians and service leads. It uses only
summary figures and trained models: no information about individual patients
is in the app, and team names are hidden on the pages that model teams'
decisions and pathways.

**What it cannot do.** The results describe what happened in practice. They
are not a guide to treating an individual patient, and differences between
teams can have many causes, including the patients they see.
"""
)

st.header("The pages")

# One section per page, from the same text as the box at the top of each page
ICONS = {"descriptive_stats": ":material/bar_chart:",
         "thrombolysis_decisions": ":material/compare_arrows:",
         "treatment_outcomes": ":material/healing:",
         "pathway_improvements": ":material/timeline:"}
for page, summary in summaries().items():
    st.subheader(summary["title"])
    st.markdown(summary_markdown(page))
    st.page_link(f"app_pages/{page}.py", label=f"Go to {summary['title']}",
                 icon=ICONS[page])
