# Invoice & Purchase Order Cross-Reference Analysis

This application analyzes invoice data and cross-references it with purchase orders using AI-powered analysis. It connects to SAP HANA databases and uses LLM capabilities to identify discrepancies, relationships, and provide business insights.

## Features

### 1. **Data Loading & Overview**
- Automatically loads three required tables: INVOICES, PURCHASE_ORDERS, and PURCHASE_ORDERS_ITEMS
- Provides comprehensive data overview with column details and sample data
- Displays record counts and data quality metrics

### 2. **AI-Powered Cross-Reference Analysis**
- **Complete Cross-Reference Analysis**: Comprehensive analysis comparing all three tables
- **Difference Analysis**: Focuses on identifying discrepancies between invoices and purchase orders
- **Custom Analysis**: Allows specific questions about the data relationships

### 3. **AI Chat Assistant**
- Interactive chat interface for querying the loaded data
- Maintains chat history for reference
- Provides business insights and actionable recommendations
- Answers specific questions about invoice and purchase order relationships

### 4. **Data Visualizations**
- Interactive charts and graphs for each table
- Statistical summaries for numeric columns
- Data quality visualizations showing missing data patterns
- Correlation analysis and distribution plots

## Prerequisites

- Python 3.8+
- SAP HANA database access
- SAP AI Core access (for LLM functionality)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd hana-agent
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure environment variables:
```bash
cp env.sample .env
```

4. Edit `.env` file with your credentials:
```bash
# AI Core Configuration
AICORE_AUTH_URL="your-auth-url"
AICORE_CLIENT_ID="your-client-id"
AICORE_CLIENT_SECRET="your-client-secret"
AICORE_BASE_URL="your-base-url"
AICORE_RESOURCE_GROUP="default"

# SAP HANA Database Configuration
HANA_ADDRESS="your-hana-server-address"
HANA_PORT="443"
HANA_USER="your-username"
HANA_PASSWORD="your-password"
HANA_ENCRYPT="True"
```

## Usage

### Running the Application

1. Start the Streamlit application:
```bash
streamlit run invoice_analysis_app.py
```

2. Open your browser and navigate to `http://localhost:8501`

### Using the Application

1. **Connect to HANA**: Click "Connect to HANA" in the sidebar
2. **Load Tables**: Click "Load Tables" to automatically find and load INVOICES, PURCHASE_ORDERS, and PURCHASE_ORDERS_ITEMS tables
3. **Analyze Data**: Use the different tabs to explore and analyze your data

### Key Workflow

1. **Data Overview Tab**: Review loaded data structure and quality
2. **Cross-Reference Analysis Tab**: Run AI-powered analysis to find relationships and discrepancies
3. **AI Chat Assistant Tab**: Ask specific questions about your data
4. **Visualizations Tab**: Explore data through interactive charts

## Expected Data Structure

The application expects three main tables:

### INVOICES Table
- Should contain invoice numbers, amounts, dates, and supplier information
- Common fields: `INVOICE_NUMBER`, `INVOICE_ID`, `AMOUNT`, `TOTAL`, `DATE`, `SUPPLIER`

### PURCHASE_ORDERS Table
- Should contain purchase order information
- Common fields: `PO_NUMBER`, `PO_ID`, `AMOUNT`, `TOTAL`, `DATE`, `SUPPLIER`

### PURCHASE_ORDERS_ITEMS Table
- Should contain line items for purchase orders
- Common fields: `PO_NUMBER`, `ITEM_ID`, `QUANTITY`, `UNIT_PRICE`, `AMOUNT`

## AI Analysis Capabilities

### Cross-Reference Analysis
- Identifies relationships between invoices and purchase orders
- Compares amounts, quantities, and other values
- Finds discrepancies and inconsistencies
- Provides data quality assessment
- Suggests business insights and recommendations

### Chat Assistant
- Natural language querying of your data
- Business-focused insights and recommendations
- Maintains conversation context
- Provides explanations for complex analysis

## Example Questions for Chat Assistant

- "How many invoices match with purchase orders?"
- "What are the largest discrepancies between invoice and PO amounts?"
- "Which suppliers have the most invoices without matching purchase orders?"
- "Find all invoices that exceed their corresponding purchase order amounts"
- "What percentage of invoices have matching purchase orders?"

## Troubleshooting

### Connection Issues
- Verify HANA credentials in `.env` file
- Check network connectivity to HANA server
- Ensure proper firewall settings

### Data Loading Issues
- Verify table names exist in your HANA database
- Check user permissions for table access
- Ensure tables contain data

### AI Analysis Issues
- Verify AI Core credentials in `.env` file
- Check AI Core service availability
- Ensure proper authentication tokens

## Files Structure

```
├── invoice_analysis_app.py    # Main Streamlit application
├── hana.py                   # HANA database connection module
├── app.py                    # Original general-purpose app
├── requirements.txt          # Python dependencies
├── .env                      # Environment variables (not in repo)
├── env.sample               # Environment variables template
└── README.md                # This file
```

## Dependencies

Key dependencies include:
- `streamlit` - Web application framework
- `pandas` - Data manipulation and analysis
- `sqlalchemy` - Database toolkit
- `hdbcli` - SAP HANA database client
- `sap-ai-sdk-gen[all]` - SAP AI Core SDK
- `langchain` - LLM framework
- `plotly` - Interactive visualizations

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the application logs in the Streamlit interface
3. Verify your environment configuration

## License

[Add your license information here]
