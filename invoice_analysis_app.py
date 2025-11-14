import streamlit as st
import pandas as pd
import json
from typing import Dict, List, Optional, Tuple
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv
import numpy as np

# Import HANA connection module
from hana import HANAConnection

#############################################################################
# GEN AI HUB SETUP
#############################################################################
from dotenv import load_dotenv
load_dotenv()
from gen_ai_hub.proxy.core.proxy_clients import get_proxy_client

proxy_client = get_proxy_client("gen-ai-hub")  # for an AI Core proxy

from langchain.prompts import PromptTemplate
from gen_ai_hub.proxy.langchain.openai import ChatOpenAI

#############################################################################
# LLM FUNCTIONS FOR INVOICE AND PURCHASE ORDER ANALYSIS
#############################################################################

def ask_llm_simple(prompt: str) -> str:
    """
    Invoke the LLM (GPT-4 via the AI Core proxy) with the provided prompt
    """
    llm = ChatOpenAI(proxy_model_name="gpt-4.1", proxy_client=proxy_client)
    response = llm.invoke(prompt).content
    return response

def cross_reference_invoices_with_llm(invoices_df: pd.DataFrame, 
                                    purchase_orders_df: pd.DataFrame, 
                                    purchase_order_items_df: pd.DataFrame) -> str:
    """
    Cross-reference invoices with purchase orders using LLM analysis
    """
    # Prepare data summary for LLM
    invoices_summary = {
        "table_name": "INVOICES",
        "total_records": len(invoices_df),
        "columns": list(invoices_df.columns),
        "sample_data": invoices_df.head(5).to_dict() if not invoices_df.empty else {},
        "invoice_numbers": invoices_df.get('INVOICE_NUMBER', invoices_df.get('INVOICE_ID', [])).tolist()[:10] if not invoices_df.empty else [],
        "total_amounts": invoices_df.select_dtypes(include=[np.number]).sum().to_dict() if not invoices_df.empty else {}
    }
    
    po_summary = {
        "table_name": "PURCHASE_ORDERS",
        "total_records": len(purchase_orders_df),
        "columns": list(purchase_orders_df.columns),
        "sample_data": purchase_orders_df.head(5).to_dict() if not purchase_orders_df.empty else {}
    }
    
    po_items_summary = {
        "table_name": "PURCHASE_ORDERS_ITEMS",
        "total_records": len(purchase_order_items_df),
        "columns": list(purchase_order_items_df.columns),
        "sample_data": purchase_order_items_df.head(5).to_dict() if not purchase_order_items_df.empty else {}
    }
    
    prompt = f"""
    Analyze and cross-reference the information between the following 3 business data tables:

    TABLE 1 - INVOICES:
    {json.dumps(invoices_summary, indent=2, default=str)}

    TABLE 2 - PURCHASE_ORDERS:
    {json.dumps(po_summary, indent=2, default=str)}

    TABLE 3 - PURCHASE_ORDERS_ITEMS:
    {json.dumps(po_items_summary, indent=2, default=str)}

    Please perform a detailed cross-reference analysis that includes:

    1. **Relationship Identification**: What fields can be used to connect invoices with purchase orders?
    
    2. **Difference Analysis**: Compare amounts, quantities, and other values between invoices and purchase orders.
    
    3. **Discrepancies Found**: Identify any differences or inconsistencies between the data sets.
    
    4. **Data Quality Assessment**: Evaluate the completeness and accuracy of the cross-referenced data.
    
    5. **Business Insights**: Provide recommendations based on the analysis findings.
    
    6. **Missing Matches**: Identify invoices that don't have corresponding purchase orders and vice versa.

    Focus on practical business implications and provide actionable insights.
    """
    
    return ask_llm_simple(prompt)

def analyze_invoice_po_differences(invoices_df: pd.DataFrame, 
                                 purchase_orders_df: pd.DataFrame,
                                 purchase_order_items_df: pd.DataFrame,
                                 specific_question: str = None) -> str:
    """
    Analyze specific differences between invoices and purchase orders
    """
    # Create a focused dataset for analysis
    analysis_data = {
        "invoices": {
            "count": len(invoices_df),
            "columns": list(invoices_df.columns),
            "amount_fields": [col for col in invoices_df.columns if any(keyword in col.upper() 
                            for keyword in ['AMOUNT', 'TOTAL', 'VALUE', 'PRICE', 'COST'])],
            "date_fields": [col for col in invoices_df.columns if any(keyword in col.upper() 
                          for keyword in ['DATE', 'TIME'])],
            "sample_records": invoices_df.head(3).to_dict() if not invoices_df.empty else {}
        },
        "purchase_orders": {
            "count": len(purchase_orders_df),
            "columns": list(purchase_orders_df.columns),
            "amount_fields": [col for col in purchase_orders_df.columns if any(keyword in col.upper() 
                            for keyword in ['AMOUNT', 'TOTAL', 'VALUE', 'PRICE', 'COST'])],
            "date_fields": [col for col in purchase_orders_df.columns if any(keyword in col.upper() 
                          for keyword in ['DATE', 'TIME'])],
            "sample_records": purchase_orders_df.head(3).to_dict() if not purchase_orders_df.empty else {}
        },
        "purchase_order_items": {
            "count": len(purchase_order_items_df),
            "columns": list(purchase_order_items_df.columns),
            "amount_fields": [col for col in purchase_order_items_df.columns if any(keyword in col.upper() 
                            for keyword in ['AMOUNT', 'TOTAL', 'VALUE', 'PRICE', 'COST'])],
            "sample_records": purchase_order_items_df.head(3).to_dict() if not purchase_order_items_df.empty else {}
        }
    }
    
    base_prompt = f"""
    Analyze the differences and relationships between these invoice and purchase order datasets:

    {json.dumps(analysis_data, indent=2, default=str)}

    Please provide:
    1. Key differences in data structure and content
    2. Potential matching fields between tables
    3. Amount/value discrepancies analysis
    4. Timeline comparison (if date fields exist)
    5. Recommendations for data reconciliation
    """
    
    if specific_question:
        prompt = f"{base_prompt}\n\nSpecific Question: {specific_question}\n\nPlease focus your analysis on answering this specific question while providing the general analysis above."
    else:
        prompt = base_prompt
    
    return ask_llm_simple(prompt)

def chat_with_invoice_data(invoices_df: pd.DataFrame, 
                          purchase_orders_df: pd.DataFrame,
                          purchase_order_items_df: pd.DataFrame,
                          user_question: str) -> str:
    """
    Chat interface for querying invoice and purchase order data
    """
    # Prepare context data
    context = {
        "invoices_info": {
            "total_records": len(invoices_df),
            "columns": list(invoices_df.columns),
            "sample_data": invoices_df.head(5).to_dict() if not invoices_df.empty else {},
            "summary_stats": invoices_df.describe().to_dict() if not invoices_df.empty else {}
        },
        "purchase_orders_info": {
            "total_records": len(purchase_orders_df),
            "columns": list(purchase_orders_df.columns),
            "sample_data": purchase_orders_df.head(5).to_dict() if not purchase_orders_df.empty else {},
            "summary_stats": purchase_orders_df.describe().to_dict() if not purchase_orders_df.empty else {}
        },
        "purchase_order_items_info": {
            "total_records": len(purchase_order_items_df),
            "columns": list(purchase_order_items_df.columns),
            "sample_data": purchase_order_items_df.head(5).to_dict() if not purchase_order_items_df.empty else {},
            "summary_stats": purchase_order_items_df.describe().to_dict() if not purchase_order_items_df.empty else {}
        }
    }
    
    prompt = f"""
    You are an expert business analyst with access to invoice and purchase order data. 
    
    Available Data Context:
    {json.dumps(context, indent=2, default=str)}
    
    User Question: {user_question}
    
    Please provide a comprehensive answer based on the available data. If you need to make assumptions, 
    state them clearly. Focus on practical business insights and actionable recommendations.
    
    If the question requires specific calculations or data manipulation that cannot be performed with 
    the available sample data, explain what additional analysis would be needed.
    """
    
    return ask_llm_simple(prompt)

#############################################################################
# STREAMLIT APP
#############################################################################

def load_required_tables(hana_connection: HANAConnection) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load the three required tables: INVOICES, PURCHASE_ORDERS, PURCHASE_ORDERS_ITEMS
    """
    invoices_df = pd.DataFrame()
    purchase_orders_df = pd.DataFrame()
    purchase_order_items_df = pd.DataFrame()
    
    # Get available tables
    available_tables = hana_connection.get_tables()
    
    # Look for the required tables (case-insensitive)
    for table_info in available_tables:
        table_name = table_info['table_name'].upper()
        schema = table_info['schema']
        
        try:
            if 'INVOICE' in table_name:
                st.info(f"Loading invoices table: {schema}.{table_info['table_name']}")
                invoices_df = hana_connection.load_table_to_dataframe(
                    table_info['table_name'], schema, limit=10000
                )
                
            elif table_name == 'PURCHASE_ORDERS':
                st.info(f"Loading purchase orders table: {schema}.{table_info['table_name']}")
                purchase_orders_df = hana_connection.load_table_to_dataframe(
                    table_info['table_name'], schema, limit=10000
                )
                
            elif 'PURCHASE_ORDER' in table_name and 'ITEM' in table_name:
                st.info(f"Loading purchase order items table: {schema}.{table_info['table_name']}")
                purchase_order_items_df = hana_connection.load_table_to_dataframe(
                    table_info['table_name'], schema, limit=10000
                )
                
        except Exception as e:
            st.warning(f"Could not load table {table_info['table_name']}: {str(e)}")
    
    return invoices_df, purchase_orders_df, purchase_order_items_df

def main():
    st.set_page_config(
        page_title="Invoice & Purchase Order Analysis",
        page_icon="🧾",
        layout="wide"
    )
    
    st.title("🧾 Invoice & Purchase Order Cross-Reference Analysis")
    st.markdown("---")
    
    # Initialize session state
    if 'hana_connection' not in st.session_state:
        st.session_state.hana_connection = None
    if 'connected' not in st.session_state:
        st.session_state.connected = False
    if 'invoices_df' not in st.session_state:
        st.session_state.invoices_df = pd.DataFrame()
    if 'purchase_orders_df' not in st.session_state:
        st.session_state.purchase_orders_df = pd.DataFrame()
    if 'purchase_order_items_df' not in st.session_state:
        st.session_state.purchase_order_items_df = pd.DataFrame()
    if 'tables_loaded' not in st.session_state:
        st.session_state.tables_loaded = False
    
    # Sidebar for connection and data loading
    with st.sidebar:
        st.header("🔗 Database Connection")
        
        if not st.session_state.connected:
            st.info("Connect to SAP HANA to start analyzing invoice and purchase order data")
            if st.button("Connect to HANA", type="primary"):
                with st.spinner("Connecting to SAP HANA..."):
                    try:
                        hana = HANAConnection()
                        if hana.connect():
                            st.session_state.hana_connection = hana
                            st.session_state.connected = True
                            st.success("✅ Connected successfully!")
                            st.rerun()
                        else:
                            st.error("❌ Connection failed!")
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
        else:
            st.success("✅ Connected to SAP HANA")
            
            if not st.session_state.tables_loaded:
                st.header("📊 Load Required Tables")
                st.info("Click to load INVOICES, PURCHASE_ORDERS, and PURCHASE_ORDERS_ITEMS tables")
                
                if st.button("Load Tables", type="primary"):
                    with st.spinner("Loading required tables..."):
                        try:
                            invoices, pos, po_items = load_required_tables(st.session_state.hana_connection)
                            
                            st.session_state.invoices_df = invoices
                            st.session_state.purchase_orders_df = pos
                            st.session_state.purchase_order_items_df = po_items
                            st.session_state.tables_loaded = True
                            
                            st.success("✅ Tables loaded successfully!")
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"❌ Error loading tables: {str(e)}")
            else:
                st.success("✅ Tables loaded")
                st.info(f"Invoices: {len(st.session_state.invoices_df)} records")
                st.info(f"Purchase Orders: {len(st.session_state.purchase_orders_df)} records")
                st.info(f"PO Items: {len(st.session_state.purchase_order_items_df)} records")
            
            if st.button("Disconnect"):
                if st.session_state.hana_connection:
                    st.session_state.hana_connection.disconnect()
                st.session_state.connected = False
                st.session_state.hana_connection = None
                st.session_state.tables_loaded = False
                st.session_state.invoices_df = pd.DataFrame()
                st.session_state.purchase_orders_df = pd.DataFrame()
                st.session_state.purchase_order_items_df = pd.DataFrame()
                st.rerun()
    
    if not st.session_state.connected:
        st.warning("Please connect to SAP HANA using the sidebar to start analyzing data.")
        return
    
    if not st.session_state.tables_loaded:
        st.info("Please load the required tables using the sidebar.")
        return
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Data Overview", 
        "🔍 Cross-Reference Analysis", 
        "💬 AI Chat Assistant", 
        "📈 Visualizations"
    ])
    
    with tab1:
        st.header("Data Overview")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("📄 Invoices")
            if not st.session_state.invoices_df.empty:
                st.metric("Total Records", len(st.session_state.invoices_df))
                st.metric("Columns", len(st.session_state.invoices_df.columns))
                
                with st.expander("Column Details"):
                    st.write("**Columns:**", list(st.session_state.invoices_df.columns))
                
                with st.expander("Sample Data"):
                    st.dataframe(st.session_state.invoices_df.head())
            else:
                st.warning("No invoice data loaded")
        
        with col2:
            st.subheader("🛒 Purchase Orders")
            if not st.session_state.purchase_orders_df.empty:
                st.metric("Total Records", len(st.session_state.purchase_orders_df))
                st.metric("Columns", len(st.session_state.purchase_orders_df.columns))
                
                with st.expander("Column Details"):
                    st.write("**Columns:**", list(st.session_state.purchase_orders_df.columns))
                
                with st.expander("Sample Data"):
                    st.dataframe(st.session_state.purchase_orders_df.head())
            else:
                st.warning("No purchase order data loaded")
        
        with col3:
            st.subheader("📋 PO Items")
            if not st.session_state.purchase_order_items_df.empty:
                st.metric("Total Records", len(st.session_state.purchase_order_items_df))
                st.metric("Columns", len(st.session_state.purchase_order_items_df.columns))
                
                with st.expander("Column Details"):
                    st.write("**Columns:**", list(st.session_state.purchase_order_items_df.columns))
                
                with st.expander("Sample Data"):
                    st.dataframe(st.session_state.purchase_order_items_df.head())
            else:
                st.warning("No purchase order items data loaded")
    
    with tab2:
        st.header("AI-Powered Cross-Reference Analysis")
        
        if (st.session_state.invoices_df.empty or 
            st.session_state.purchase_orders_df.empty or 
            st.session_state.purchase_order_items_df.empty):
            st.warning("All three tables must be loaded to perform cross-reference analysis.")
        else:
            st.info("Use AI to analyze and cross-reference invoice data with purchase orders")
            
            analysis_type = st.selectbox(
                "Select Analysis Type:",
                [
                    "Complete Cross-Reference Analysis",
                    "Difference Analysis",
                    "Custom Analysis"
                ]
            )
            
            if analysis_type == "Complete Cross-Reference Analysis":
                if st.button("🤖 Perform Complete Analysis", type="primary"):
                    with st.spinner("AI is performing cross-reference analysis..."):
                        analysis = cross_reference_invoices_with_llm(
                            st.session_state.invoices_df,
                            st.session_state.purchase_orders_df,
                            st.session_state.purchase_order_items_df
                        )
                        
                        st.markdown("### Complete Cross-Reference Analysis Results")
                        st.markdown(analysis)
            
            elif analysis_type == "Difference Analysis":
                if st.button("🔍 Analyze Differences", type="primary"):
                    with st.spinner("AI is analyzing differences..."):
                        analysis = analyze_invoice_po_differences(
                            st.session_state.invoices_df,
                            st.session_state.purchase_orders_df,
                            st.session_state.purchase_order_items_df
                        )
                        
                        st.markdown("### Difference Analysis Results")
                        st.markdown(analysis)
            
            elif analysis_type == "Custom Analysis":
                custom_question = st.text_area(
                    "Enter your specific analysis question:",
                    placeholder="e.g., Find all invoices that don't match any purchase order amounts...",
                    height=100
                )
                
                if st.button("🎯 Perform Custom Analysis") and custom_question:
                    with st.spinner("AI is performing custom analysis..."):
                        analysis = analyze_invoice_po_differences(
                            st.session_state.invoices_df,
                            st.session_state.purchase_orders_df,
                            st.session_state.purchase_order_items_df,
                            custom_question
                        )
                        
                        st.markdown("### Custom Analysis Results")
                        st.markdown(analysis)
    
    with tab3:
        st.header("AI Chat Assistant")
        
        if (st.session_state.invoices_df.empty or 
            st.session_state.purchase_orders_df.empty or 
            st.session_state.purchase_order_items_df.empty):
            st.warning("All three tables must be loaded to use the chat assistant.")
        else:
            st.info("Ask questions about your invoice and purchase order data!")
            
            # Chat history
            if 'chat_history' not in st.session_state:
                st.session_state.chat_history = []
            
            # Display chat history
            if st.session_state.chat_history:
                st.markdown("### Chat History")
                for i, (question, answer) in enumerate(st.session_state.chat_history):
                    with st.expander(f"Q{i+1}: {question[:100]}...", expanded=(i == len(st.session_state.chat_history)-1)):
                        st.markdown(f"**Question:** {question}")
                        st.markdown(f"**Answer:** {answer}")
            
            # New question input
            user_question = st.text_area(
                "Ask a question about your data:",
                placeholder="Examples:\n- How many invoices match with purchase orders?\n- What are the largest discrepancies between invoice and PO amounts?\n- Which suppliers have the most invoices?",
                height=120
            )
            
            col1, col2 = st.columns([1, 4])
            with col1:
                if st.button("🤖 Ask AI", type="primary") and user_question:
                    with st.spinner("AI is analyzing your question..."):
                        answer = chat_with_invoice_data(
                            st.session_state.invoices_df,
                            st.session_state.purchase_orders_df,
                            st.session_state.purchase_order_items_df,
                            user_question
                        )
                        
                        # Add to chat history
                        st.session_state.chat_history.append((user_question, answer))
                        
                        st.rerun()
            
            with col2:
                if st.button("🗑️ Clear Chat History"):
                    st.session_state.chat_history = []
                    st.rerun()
    
    with tab4:
        st.header("Data Visualizations")
        
        if (st.session_state.invoices_df.empty and 
            st.session_state.purchase_orders_df.empty and 
            st.session_state.purchase_order_items_df.empty):
            st.warning("No data loaded for visualization.")
        else:
            viz_table = st.selectbox(
                "Select table to visualize:",
                [
                    "Invoices" if not st.session_state.invoices_df.empty else None,
                    "Purchase Orders" if not st.session_state.purchase_orders_df.empty else None,
                    "Purchase Order Items" if not st.session_state.purchase_order_items_df.empty else None,
                ],
                index=0
            )
            
            if viz_table == "Invoices" and not st.session_state.invoices_df.empty:
                df = st.session_state.invoices_df
            elif viz_table == "Purchase Orders" and not st.session_state.purchase_orders_df.empty:
                df = st.session_state.purchase_orders_df
            elif viz_table == "Purchase Order Items" and not st.session_state.purchase_order_items_df.empty:
                df = st.session_state.purchase_order_items_df
            else:
                df = pd.DataFrame()
            
            if not df.empty:
                st.subheader(f"Visualizations for {viz_table}")
                
                # Basic statistics
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown("#### Numeric Columns Statistics")
                    numeric_cols = df.select_dtypes(include=['number']).columns
                    if len(numeric_cols) > 0:
                        st.dataframe(df[numeric_cols].describe(), use_container_width=True)
                    else:
                        st.info("No numeric columns found.")
                
                with col2:
                    st.markdown("#### Data Quality Overview")
                    quality_data = {
                        'Column': df.columns,
                        'Null Count': df.isnull().sum(),
                        'Null %': (df.isnull().sum() / len(df) * 100).round(2)
                    }
                    quality_df = pd.DataFrame(quality_data)
                    
                    fig = px.bar(quality_df, x='Column', y='Null %', 
                               title="Missing Data Percentage by Column")
                    fig.update_xaxis(tickangle=45)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Interactive visualizations
                if len(numeric_cols) > 0:
                    st.markdown("#### Interactive Visualizations")
                    
                    viz_type = st.selectbox(
                        "Select visualization type:",
                        ["Histogram", "Box Plot", "Correlation Heatmap", "Scatter Plot"]
                    )
                    
                    if viz_type == "Histogram":
                        col_to_plot = st.selectbox("Select column:", numeric_cols)
                        fig = px.histogram(df, x=col_to_plot, title=f"Distribution of {col_to_plot}")
                        st.plotly_chart(fig, use_container_width=True)
                    
                    elif viz_type == "Box Plot":
                        col_to_plot = st.selectbox("Select column:", numeric_cols)
                        fig = px.box(df, y=col_to_plot, title=f"Box Plot of {col_to_plot}")
                        st.plotly_chart(fig, use_container_width=True)
                    
                    elif viz_type == "Correlation Heatmap":
                        if len(numeric_cols) > 1:
                            corr_matrix = df[numeric_cols].corr()
                            fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                                          title="Correlation Heatmap")
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info("Need at least 2 numeric columns for correlation.")
                    
                    elif viz_type == "Scatter Plot":
                        if len(numeric_cols) >= 2:
                            col1, col2 = st.columns([1, 1])
                            with col1:
                                x_col = st.selectbox("X-axis:", numeric_cols)
                            with col2:
                                y_col = st.selectbox("Y-axis:", [col for col in numeric_cols if col != x_col])
                            
                            fig = px.scatter(df, x=x_col, y=y_col, 
                                           title=f"Scatter Plot: {x_col} vs {y_col}")
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info("Need at least 2 numeric columns for scatter plot.")

if __name__ == "__main__":
    main()
