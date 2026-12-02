-- Q1: Revenue by Plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge_amount,
    COUNT(DISTINCT s.subscriber_id) AS unique_subscribers
FROM subscribers s
JOIN plans p
    ON s.plan_id = p.plan_id
JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
WHERE LOWER(TRIM(r.status)) = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;


-- Q2: Subscribers who never made a successful recharge

SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.monthly_recharge_inr,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND  LOWER(TRIM(r.status)) = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- Q3: Rank subscribers by successful recharge spending within each city

WITH subscriber_spending AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_spending
    FROM subscribers s
    JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE LOWER(TRIM(r.status)) = 'success'
    GROUP BY
        s.subscriber_id,
        s.city
)
SELECT
    subscriber_id,
    city,
    total_spending,

    RANK() OVER (
        PARTITION BY city
        ORDER BY total_spending DESC
    ) AS spending_rank,

    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_spending DESC
    ) AS dense_spending_rank,

    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_spending DESC, subscriber_id
    ) AS row_num

FROM subscriber_spending
ORDER BY city, total_spending DESC, subscriber_id;

--Running Total of Successful Recharges
SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING
        AND CURRENT ROW
    ) AS running_total

FROM recharges
WHERE subscriber_id = 'TP00010'
    AND LOWER(TRIM(status)) = 'success'
ORDER BY recharge_date, recharge_id;