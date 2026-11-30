FINANCIAL_HEALTH_FLAGS = {
    # 1. Core Liquidity, Debt & Cashflow
    "DTI_WATCH_30_40_PCT": {
        "category": "dti",
        "severity": "WATCH",
    },
    "DTI_HIGH_RISK_OVER_40_PCT": {
        "category": "dti",
        "severity": "HIGH_RISK",
    },
    "NEGATIVE_MONTHLY_CASHFLOW": {
        "category": "cashflow",
        "severity": "HIGH_RISK",
    },
    "SAVINGS_RATE_BELOW_TARGET": {
        "category": "savings_rate",
        "severity": "WATCH",
    },
    "SAVINGS_RATE_ZERO_OR_NEGATIVE": {
        "category": "savings_rate",
        "severity": "HIGH_RISK",
    },
    "RESERVE_BELOW_3_MONTHS_RUNWAY": {
        "category": "liquidity_runway",
        "severity": "WATCH",
    },
    "RESERVE_BELOW_1_MONTH_RUNWAY": {
        "category": "liquidity_runway",
        "severity": "HIGH_RISK",
    },
    "RESERVE_DEPLETED": {
        "category": "liquidity_runway",
        "severity": "HIGH_RISK",
    },

    # 2. 50 / 30 / 20 Allocation Ratio
    "ALLOC_NEEDS_OVER_50_PCT": {
        "category": "allocation_50_30_20",
        "severity": "WATCH",
    },
    "ALLOC_NEEDS_CRITICAL_OVER_60_PCT": {
        "category": "allocation_50_30_20",
        "severity": "HIGH_RISK",
    },
    "ALLOC_WANTS_BASELINE_OVER_30_PCT": {
        "category": "allocation_50_30_20",
        "severity": "WATCH",
    },
    "ALLOC_WANTS_SPIKE_OVER_30_PCT": {
        "category": "allocation_50_30_20",
        "severity": "WATCH",
    },
    "ALLOC_SAVINGS_DEBT_BELOW_20_PCT": {
        "category": "allocation_50_30_20",
        "severity": "WATCH",
    },

    # 3. Category Expense Benchmarks
    "HOUSING_OVER_39_PCT_GROSS": {
        "category": "expense_benchmark",
        "severity": "WATCH",
    },
    "TRANSPORT_OVER_15_PCT_GROSS": {
        "category": "expense_benchmark",
        "severity": "WATCH",
    },
    "HEALTHCARE_OVER_5_PCT_GROSS": {
        "category": "expense_benchmark",
        "severity": "WATCH",
    },
    "FOOD_OVER_15_PCT_GROSS": {
        "category": "expense_benchmark",
        "severity": "WATCH",
    },
    "FOOD_OVER_12_PCT_EXPENSE": {
        "category": "expense_benchmark",
        "severity": "WATCH",
    },
    "CHILDCARE_OVER_10_PCT_GROSS": {
        "category": "expense_benchmark",
        "severity": "WATCH",
    },
    "PLANNED_SAVINGS_BELOW_15_PCT_GROSS": {
        "category": "expense_benchmark",
        "severity": "WATCH",
    },
}