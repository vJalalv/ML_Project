import sys
from pathlib import Path

import streamlit as st


GUI_DIR = Path(__file__).resolve().parent

for folder in ("text", "image", "numerical"):
    folder_path = str(GUI_DIR / folder)

    if folder_path not in sys.path:
        sys.path.insert(0, folder_path)



def home():

    st.title("Machine Learning Project")

    st.write("Choose a machine learning module to get started.")

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button(
            "Text",
            icon=":material/description:",
            use_container_width=True
        ):
            st.switch_page(text_page)

        st.caption("SMS Spam Detection")

    with col2:
        if st.button(
            "Image",
            icon=":material/image:",
            use_container_width=True
        ):
            st.switch_page(image_page)

        st.caption("Animal Species Classification")

    with col3:
        if st.button(
            "Numerical",
            icon=":material/bar_chart:",
            use_container_width=True
        ):
            st.switch_page(numerical_page)

        st.caption("Medical Insurance Cost Prediction")



home_page = st.Page(
    home,
    title="Main",
    icon=":material/home:",
    default=True
)

text_page = st.Page(
    "text/app.py",
    title="Text",
    url_path="text"
)

image_page = st.Page(
    "image/app.py",
    title="Image",
    url_path="image"
)

numerical_page = st.Page(
    "numerical/numerical_gui.py",
    title="Numerical",
    url_path="numerical"
)


page = st.navigation(
    [
        home_page,
        text_page,
        image_page,
        numerical_page
    ],
    position="hidden"
)



if page.url_path != home_page.url_path:

    if st.sidebar.button(
        "Back to Main",
        icon=":material/arrow_back:",
        use_container_width=True
    ):
        st.switch_page(home_page)


page.run()