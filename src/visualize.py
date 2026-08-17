import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set global executive visual theme
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.sans-serif': 'Arial',
    'font.family': 'sans-serif',
    'figure.titlesize': 14,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10
})

# Custom Corporate Palette (Blue = Retained/Neutral, Red/Coral = Churn/Risk, Gold = Highlight)
PALETTE_RETAINED = '#2b5c8f'
PALETTE_CHURN = '#e74c3c'
PALETTE_NEUTRAL = '#7f8c8d'

class ExecutiveStorytellerPipeline:
    def __init__(self, data_url: str):
        self.data_url = data_url
        self.df = None

    def load_and_prep_data(self) -> pd.DataFrame:
        """Loads and prepares dataset with clean financial types and calculated metrics."""
        print("[SETUP] Loading telemetry dataset...")
        self.df = pd.read_csv(self.data_url)
        
        # Clean financial implicit nulls
        self.df['TotalCharges'] = self.df['TotalCharges'].replace(' ', np.nan)
        self.df['TotalCharges'] = pd.to_numeric(self.df['TotalCharges']).fillna(0.0)
        
        # Binary target normalization
        self.df['Churn_Numeric'] = self.df['Churn'].map({'Yes': 1, 'No': 0})
        
        # Feature Engineering: Tenure Cohorts for Executive Grouping
        bins = [0, 12, 24, 48, 72]
        labels = ['0-1 Year', '1-2 Years', '2-4 Years', '4+ Years']
        self.df['TenureCohort'] = pd.cut(self.df['tenure'], bins=bins, labels=labels, include_lowest=True)
        
        print(f"[SETUP] Successfully processed {len(self.df)} customer records.")
        return self.df

    def generate_all_visualizations(self):
        """Generates 5 advanced visualizations for the narrative report."""
        print("\n[VISUALS] Generating 5 Executive Narrative Charts...")

        # -------------------------------------------------------------------------
        # CHART 1: Executive KPI Summary — Churn Rate & Monthly Revenue at Risk
        # -------------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(8, 4.5))
        churn_counts = self.df['Churn'].value_counts()
        churn_percentages = self.df['Churn'].value_counts(normalize=True) * 100
        
        bars = ax.bar(['Retained Customers', 'Churned Customers'], churn_counts, 
                      color=[PALETTE_RETAINED, PALETTE_CHURN], width=0.55)
        
        # Direct Value Annotations
        for bar, pct in zip(bars, churn_percentages):
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, yval / 2, 
                    f"{yval:,}\n({pct:.1f}%)", ha='center', va='center', 
                    color='white', fontweight='bold', fontsize=12)

        ax.set_title("Figure 1: Overall Subscriber Retention vs. Customer Attrition", fontweight='bold')
        ax.set_ylabel("Customer Count")
        ax.grid(axis='x')
        plt.tight_layout()
        plt.savefig("chart1_churn_overview.png", dpi=300)
        plt.close()
        print("--> Generated: chart1_churn_overview.png")

        # -------------------------------------------------------------------------
        # CHART 2: Revenue Risk Breakdown — Tenure Cohorts vs. Average Monthly Charges
        # -------------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(9, 5))
        cohort_summary = self.df.groupby(['TenureCohort', 'Churn'], observed=True)['MonthlyCharges'].mean().reset_index()
        
        sns.barplot(data=cohort_summary, x='TenureCohort', y='MonthlyCharges', hue='Churn',
                    palette={'No': PALETTE_RETAINED, 'Yes': PALETTE_CHURN}, ax=ax)
        
        ax.set_title("Figure 2: Average Monthly Charges Across Tenure Cohorts by Churn Status", fontweight='bold')
        ax.set_xlabel("Customer Tenure Group")
        ax.set_ylabel("Average Monthly Charges ($)")
        ax.legend(title="Customer Status", labels=['Retained', 'Churned'])
        
        # Add callout text for high-risk early cohort
        ax.annotate('Critical Risk Window:\nHigh monthly bills drive early exit', 
                    xy=(0, 75), xytext=(0.5, 90),
                    arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6),
                    fontsize=10, fontweight='bold', color='#c0392b')

        plt.tight_layout()
        plt.savefig("chart2_tenure_revenue_risk.png", dpi=300)
        plt.close()
        print("--> Generated: chart2_tenure_revenue_risk.png")

        # -------------------------------------------------------------------------
        # CHART 3: Contract Type Impact — Stacked Percentage Bar Chart
        # -------------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(9, 5))
        contract_churn = pd.crosstab(self.df['Contract'], self.df['Churn'], normalize='index') * 100
        
        contract_churn.plot(kind='bar', stacked=True, color=[PALETTE_RETAINED, PALETTE_CHURN], ax=ax, width=0.5)
        
        ax.set_title("Figure 3: Subscription Churn Exposure by Contract Term Type", fontweight='bold')
        ax.set_xlabel("Contract Agreement Type")
        ax.set_ylabel("Percentage of Customer Segment (%)")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.legend(title="Status", labels=['Retained', 'Churned'], loc='upper right')

        # Annotate exact percentages
        for p in ax.patches:
            height = p.get_height()
            width = p.get_width()
            x, y = p.get_xy() 
            if height > 5: # Only label substantial segments
                ax.text(x + width/2, y + height/2, f"{height:.1f}%", 
                        ha='center', va='center', color='white', fontweight='bold', fontsize=10)

        plt.tight_layout()
        plt.savefig("chart3_contract_churn_stack.png", dpi=300)
        plt.close()
        print("--> Generated: chart3_contract_churn_stack.png")

        # -------------------------------------------------------------------------
        # CHART 4: Internet Service Tier Vulnerability — Grouped Clustered Chart
        # -------------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.countplot(data=self.df, x='InternetService', hue='Churn', 
                      palette={'No': PALETTE_RETAINED, 'Yes': PALETTE_CHURN}, ax=ax)
        
        ax.set_title("Figure 4: Churn Volume Distribution by Internet Service Technology", fontweight='bold')
        ax.set_xlabel("Internet Service Infrastructure Tier")
        ax.set_ylabel("Total Customer Count")
        ax.legend(title="Status", labels=['Retained', 'Churned'])
        
        plt.tight_layout()
        plt.savefig("chart4_internet_service_vulnerability.png", dpi=300)
        plt.close()
        print("--> Generated: chart4_internet_service_vulnerability.png")

        # -------------------------------------------------------------------------
        # CHART 5: Financial Distribution Density — Violin Plot of Total Spend
        # -------------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.violinplot(data=self.df, x='Contract', y='TotalCharges', hue='Churn',
                       split=True, inner="quartile", palette={'No': PALETTE_RETAINED, 'Yes': PALETTE_CHURN}, ax=ax)
        
        ax.set_title("Figure 5: Total Lifetime Spend Distribution Split by Contract & Churn Status", fontweight='bold')
        ax.set_xlabel("Contract Category")
        ax.set_ylabel("Total Lifetime Charges ($)")
        ax.legend(title="Status", labels=['Retained', 'Churned'], loc='upper left')

        plt.tight_layout()
        plt.savefig("chart5_lifetime_spend_violin.png", dpi=300)
        plt.close()
        print("--> Generated: chart5_lifetime_spend_violin.png")

# Run Pipeline
if __name__ == "__main__":
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    pipeline = ExecutiveStorytellerPipeline(data_url=url)
    pipeline.load_and_prep_data()
    pipeline.generate_all_visualizations()
    print("\n[COMPLETE] All visual deliverables generated successfully.")