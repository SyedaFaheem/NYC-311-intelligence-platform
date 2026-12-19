-- NYC 311: Complaint category demand and ranking

WITH complaint_summary AS (

    SELECT
        complaint_type,

        COUNT(*) AS total_requests,

        ROUND(
            MEDIAN(resolution_hours) FILTER (
                WHERE has_valid_resolution
            ),
            2
        ) AS median_resolution_hours,

        COUNT(*) FILTER (
            WHERE status <> 'CLOSED'
        ) AS non_closed_requests

    FROM requests

    GROUP BY complaint_type

)

SELECT
    DENSE_RANK() OVER (
        ORDER BY total_requests DESC
    ) AS complaint_rank,

    complaint_type,
    total_requests,

    ROUND(
        100.0 * total_requests /
        SUM(total_requests) OVER (),
        2
    ) AS request_share_percentage,

    median_resolution_hours,
    non_closed_requests

FROM complaint_summary

ORDER BY complaint_rank, complaint_type

LIMIT 20;