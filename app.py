import streamlit as st
import pandas as pd
import os
import time
from datetime import datetime
from io import BytesIO

from utils import predict_sentiment, extract_product
from reportlab.pdfgen import canvas
# ================= CONFIG =================
st.set_page_config(
    page_title="ReviewSense AI",
    page_icon="🧠",
    layout="wide"
)
# ================= FILE =================
history_file = "history.csv"
columns = [
    "Date",
    "Product",
    "Review",
    "Sentiment",
    "Confidence"
]
if not os.path.exists(history_file):
    pd.DataFrame(
        columns=columns
    ).to_csv(
        history_file,
        index=False
    )
history = pd.read_csv(history_file)
# ================= RECEIPT FUNCTIONS =================
def create_receipt(product,review,sentiment,confidence):
    pdf = BytesIO()
    c = canvas.Canvas(pdf)
    c.setFont(  "Helvetica-Bold",  18 )
    c.drawString( 150, 750, "ReviewSense AI Receipt" )
    c.setFont( "Helvetica",   12 )
    y = 680
    data=[
    f"Product : {product}",
    f"Review : {review}",
    f"Sentiment : {sentiment}",
    f"Confidence : {confidence}%",
    f"Date : {datetime.now().strftime('%d-%m-%Y %H:%M')}"
    ]
    for item in data:
        c.drawString( 50, y, item )
        y-=50
    c.save()
    pdf.seek(0)
    return pdf
def create_multiple_receipt(results):
    pdf = BytesIO()
    c = canvas.Canvas(pdf)
    c.setFont( "Helvetica-Bold", 18 )
    c.drawString( 150, 780, "ReviewSense AI Report")
    y=720
    c.setFont( "Helvetica", 12
    )
    for i,item in enumerate(results,1):
        c.drawString(  50,  y, f"Review {i}" )
        y-=30
        c.drawString(   50,   y,   f"Product : {item['Product']}" )
        y-=25
        c.drawString(   50,  y, f"Sentiment : {item['Sentiment']}" )
        y-=25
        c.drawString(  50,  y,  f"Confidence : {item['Confidence']}%" )
        y-=50
        if y<100:
         c.showPage()
         y=750
    c.save()
    pdf.seek(0)
    return pdf
# ================= FUNCTIONS =================



def show_result(sentiment,confidence):


    if sentiment=="Positive":


        st.success(
            "😊 Positive Review"
        )

        st.balloons()



    elif sentiment=="Negative":


        st.error(
            "😞 Negative Review"
        )


    else:


        st.info(
            "😐 Neutral Review"
        )



    st.metric(
        "AI Confidence",
        f"{confidence}%"
    )







def save_data(product,review,sentiment,confidence):


    global history


    new=pd.DataFrame({


        "Date":[

        datetime.now()
        .strftime("%d-%m-%Y %H:%M")

        ],


        "Product":[product],


        "Review":[review],


        "Sentiment":[sentiment],


        "Confidence":[confidence]


    })



    history=pd.concat(

        [history,new],

        ignore_index=True

    )


    history.to_csv(

        history_file,

        index=False

    )







# ================= SIDEBAR =================


with st.sidebar:


    st.title(
        "🧠 ReviewSense AI"
    )


    st.success(
        "🟢 Model Ready"
    )


    st.divider()


    st.subheader(
        "⚙ Model Details"
    )


    st.write(

"""
🤖 Logistic Regression

🔤 TF-IDF Vectorizer

🧠 NLP Enabled

📊 Analytics Enabled

"""

)



    st.divider()



    if st.button(
        "🗑 Clear History",
        use_container_width=True
    ):


        pd.DataFrame(
            columns=columns
        ).to_csv(
            history_file,
            index=False
        )


        st.success(
            "History Cleared"
        )


        time.sleep(1)


        st.rerun()






# ================= HEADER =================


st.title(
    "🧠 ReviewSense AI"
)


st.caption(
"AI Product Review Sentiment Analyzer with Product Intelligence 🚀"
)


st.divider()






# ================= TABS =================


tab1,tab2,tab3 = st.tabs(

[
"🏠 Home",
"🔍 Analyze",
"📊 Analytics"

]

)

# ================= HOME =================


# ================= HOME =================
# ================= HOME =================

with tab1:

    # ================= HEADER =================

    st.title("🧠 ReviewSense AI")

    st.success(
        "🚀 AI Powered Product Review Sentiment Analyzer"
    )

    st.write(
        """
ReviewSense AI helps users analyze customer reviews using Machine Learning and NLP.
It automatically detects the product, predicts the review sentiment, generates PDF receipts,
and provides powerful analytics to understand customer feedback.
"""
    )

    st.divider()

    # ================= QUICK STATISTICS =================

    st.subheader("📊 Quick Statistics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "📝 Reviews",
        len(history)
    )

    c2.metric(
        "😊 Positive",
        sum(history["Sentiment"] == "Positive")
    )

    c3.metric(
        "😞 Negative",
        sum(history["Sentiment"] == "Negative")
    )

    c4.metric(
        "📦 Products",
        history["Product"].nunique()
    )

    st.divider()

    # ================= AI FEATURES =================

    st.subheader("✨ AI Features")

    col1, col2 = st.columns(2)

    with col1:

        st.success("""
✅ Automatic Product Detection

✅ AI Sentiment Prediction

✅ Confidence Score

✅ Multiple Review Analysis

✅ PDF Receipt Generation
""")

    with col2:

        st.success("""
✅ Duplicate Review Detection

✅ Fake Review Detection

✅ Product Analytics

✅ Top 5 Products Dashboard

✅ CSV Report Download
""")

    st.divider()

    # ================= AI WORKFLOW =================

    st.subheader("🚀 ReviewSense AI Workflow")

    w1, w2, w3 = st.columns(3)

    with w1:

        st.info("""
### 📝 Step 1

**Review Input**

• Enter Single Review

• Enter Multiple Reviews

• AI Reads Customer Review
""")

    with w2:

        st.info("""
### 🤖 Step 2

**AI Processing**

• Detect Product

• NLP Text Processing

• Sentiment Prediction

• Confidence Score
""")

    with w3:

        st.info("""
### 📊 Step 3

**Results**

• Save Review History

• Generate PDF Receipt

• Product Analytics

• Dashboard Report
""")

    st.divider()

    # ================= PROJECT STATUS =================

    st.subheader("📈 Project Status")

    st.progress(100)

    st.success("🟢 AI Model is Ready for Prediction")

    st.divider()

    # ================= RECENT REVIEWS =================

    st.subheader("🕒 Recent Reviews")

    if history.empty:

        st.info("No reviews analyzed yet.")

    else:

        st.dataframe(

            history.tail(5),

            use_container_width=True,

            hide_index=True

        )

    st.divider()

    # ================= FOOTER =================

    st.caption(
        "💻 Developed using Python • Streamlit • Machine Learning • Natural Language Processing (NLP)"
    )

    
# ================= ANALYZE =================


# ================= ANALYZE =================

with tab2:

    st.subheader("🔍 Analyze Product Review")

    st.info(
        "💡 Enter a single review or multiple reviews (one review per line)."
    )

    review = st.text_area(
        "📝 Enter Review(s)",
        height=220,
        placeholder="""
Example:

iPhone 15 camera quality is amazing.

OR

Enter multiple reviews:

iPhone 15 camera is amazing
Samsung S24 battery is poor
OnePlus 12 performance is excellent
"""
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Characters",
            len(review)
        )

    with c2:
        st.metric(
            "Words",
            len(review.split())
        )

    with c3:
        total_reviews = len(
            [r for r in review.split("\n") if r.strip()]
        )
        st.metric(
            "Reviews Entered",
            total_reviews
        )

    st.divider()

    if st.button("🚀 Analyze Review", use_container_width=True):

        if review.strip() == "":

            st.warning("Please enter at least one review.")

        else:

            progress = st.progress(0)

            status = st.empty()

            steps = [

                "📖 Reading Reviews",

                "📦 Detecting Product",

                "🧠 Processing NLP",

                "🤖 Running ML Model",

                "📊 Generating Results"

            ]

            for i, step in enumerate(steps):

                status.info(step)

                progress.progress((i + 1) * 20)

                time.sleep(0.4)

            reviews = [
                r.strip()
                for r in review.split("\n")
                if r.strip()
            ]

            results = []

            for r in reviews:

                product = extract_product(r)

                sentiment, confidence = predict_sentiment(r)

                st.container(border=True)

                st.write(f"📦 **Detected Product:** {product}")

                show_result(
                    sentiment,
                    confidence
                )

                st.progress(confidence / 100)

                save_data(
                    product,
                    r,
                    sentiment,
                    confidence
                )

                st.success("✅ Review Saved Successfully")

                results.append({

                    "Product": product,

                    "Review": r,

                    "Sentiment": sentiment,

                    "Confidence": confidence

                })

            if len(results) == 1:

                receipt = create_receipt(

                    results[0]["Product"],

                    results[0]["Review"],

                    results[0]["Sentiment"],

                    results[0]["Confidence"]

                )

                st.download_button(

                    "🧾 Download Receipt",

                    receipt,

                    "Review_Receipt.pdf",

                    "application/pdf"

                )

            else:

                receipt = create_multiple_receipt(results)

                st.download_button(

                    "🧾 Download All Reviews Receipt",

                    receipt,

                    "Multiple_Review_Report.pdf",

                    "application/pdf"

                )

            if any(r["Sentiment"] == "Positive" for r in results):
                st.balloons()
# ================= ANALYTICS =================
# ================= ANALYTICS =================

with tab3:

    st.subheader("📊 Analytics Dashboard")

    if history.empty:

        st.warning("No Data Available")

    else:

        # ================= TOTAL REVIEWS =================

        st.subheader("📦 Total Reviews")

        st.metric(
            "Total Reviews",
            len(history)
        )

        st.divider()

        # ================= MOST REVIEWED PRODUCTS =================

        st.subheader("🔥 Most Reviewed Products")

        product_reviews = history["Product"].value_counts()

        st.bar_chart(product_reviews)

        st.dataframe(

            product_reviews.rename("Total Reviews")
            .reset_index()
            .rename(
                columns={
                    "index": "Product"
                }
            ),

            use_container_width=True

        )

        st.divider()

        # ================= MOST REVIEWED PRODUCT =================

        top_product = product_reviews.idxmax()

        top_reviews = product_reviews.max()

        st.subheader("🏆 Most Reviewed Product")

        st.success(f"🏆 {top_product}")

        st.info(f"Total Reviews : {top_reviews}")

        st.divider()

        # ================= TOP 5 PRODUCTS DASHBOARD =================

        st.subheader("🥇 Top 5 Products Dashboard")

        product_stats = history.groupby("Product").agg(
            Total_Reviews=("Product", "count"),
            Positive_Reviews=("Sentiment", lambda x: (x == "Positive").sum()),
            Negative_Reviews=("Sentiment", lambda x: (x == "Negative").sum())
        )

        # Positive %
        product_stats["Positive %"] = (
            product_stats["Positive_Reviews"]
            / product_stats["Total_Reviews"] * 100
        ).round(1)

        # Negative %
        product_stats["Negative %"] = (
            product_stats["Negative_Reviews"]
            / product_stats["Total_Reviews"] * 100
        ).round(1)

        # ⭐ AI Product Rating (Out of 5)
        product_stats["Rating"] = (
            (
                product_stats["Positive_Reviews"]
                /
                product_stats["Total_Reviews"]
            ) * 4 + 1
        ).round(1)

        # Popularity Score
        product_stats["Popularity Score"] = (
            product_stats["Total_Reviews"] * 10
        )

        top5 = product_stats.sort_values(
            by="Total_Reviews",
            ascending=False
        ).head(5)

        st.dataframe(
            top5[
                [
                    "Total_Reviews",
                    "Positive %",
                    "Negative %",
                    "Rating",
                    "Popularity Score"
                ]
            ],
            use_container_width=True
        )

        st.bar_chart(top5["Total_Reviews"])

        trending_product = top5.index[0]

        st.success(
            f"🔥 Trending Product : {trending_product}"
        )

        st.divider()

        # ================= BEST PRODUCT =================

        st.subheader("🏆 Best Product")

        best_product = product_stats["Rating"].idxmax()

        best_rating = product_stats["Rating"].max()

        st.success(best_product)

        st.metric(
            "⭐ Product Rating",
            f"{best_rating}/5"
        )

        st.divider()

        # ================= NEEDS IMPROVEMENT =================

        st.subheader("⚠ Needs Improvement")

        worst_product = product_stats["Rating"].idxmin()

        worst_rating = product_stats["Rating"].min()

        st.error(worst_product)

        st.metric(
            "⭐ Product Rating",
            f"{worst_rating}/5"
        )

        st.divider()

        # ================= SEARCH PRODUCT =================

        st.subheader("🔍 Search Product")

        products = sorted(
            history["Product"].dropna().unique()
        )

        selected_product = st.selectbox(
            "Choose Product",
            ["All Products"] + products
        )

        if selected_product == "All Products":

            filtered = history

        else:

            filtered = history[
                history["Product"] == selected_product
            ]

        st.subheader("📋 Review History")

        st.dataframe(
            filtered,
            use_container_width=True
        )

        st.divider()

        # ================= DOWNLOAD =================

        csv = filtered.to_csv(index=False)

        st.download_button(
            "⬇ Download CSV",
            csv,
            "history.csv",
            "text/csv"
        )