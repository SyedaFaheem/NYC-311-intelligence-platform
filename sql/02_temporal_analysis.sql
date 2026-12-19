-- NYC 311: Monthly service request trends

WITH monthly_requests AS (

    SELECT
        CAST(
            DATE_TRUNC('month', created_date)
            AS DATE
        ) AS request_month,

        COUNT(*) AS total_requests

    FROM requests

    GROUP BY 1

),

monthly_comparison AS (

    SELECT
        request_month,
        total_requests,

        LAG(total_requests) OVER (
            ORDER BY request_month
        ) AS previous_month_requests

    FROM monthly_requests

)

SELECT
    request_month,
    total_requests,
    previous_month_requests,

    total_requests - previous_month_requests
        AS monthly_change,

    ROUND(
        100.0 *
        (total_requests - previous_month_requests)
        / NULLIF(previous_month_requests, 0),
        2
    ) AS monthly_change_percentage

FROM monthly_comparison

ORDER BY request_month;