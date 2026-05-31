WITH staging AS (
    SELECT * FROM {{ ref('stg_customers') }}
)
SELECT 
    *,
    -- Feature engineering: Phân nhóm thu nhập
    CASE 
        WHEN person_income < 30000 THEN 'Low'
        WHEN person_income BETWEEN 30000 AND 80000 THEN 'Medium'
        WHEN person_income BETWEEN 80000 AND 150000 THEN 'High'
        ELSE 'Very High'
    END AS income_group,
    -- Feature engineering: Tỷ lệ khoản vay trên thu nhập đã có sẵn (loan_percent_income)
    -- Thêm logic gắn cờ rủi ro cao nếu khoản vay chiếm > 40% thu nhập
    CASE 
        WHEN loan_percent_income > 0.4 THEN 1
        ELSE 0
    END AS is_high_risk_loan
FROM staging
WHERE person_age <= 100 -- Loại bỏ dữ liệu nhiễu (tuổi > 100)
  AND person_emp_length <= 60 -- Kinh nghiệm làm việc > 60 năm thường là lỗi nhập liệu
