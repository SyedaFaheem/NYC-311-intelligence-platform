-- NYC 311: Geographic demand and performance

SELECT
    borough,

    COUNT(*) AS total_requests,

    ROUND(
        100.0 * COUNT(*) /
        SUM(COUNT(*)) OVER (),
        2
    ) AS request_share_percentage,

    COUNT(*) FILTER (
        WHERE status = 'CLOSED'
    ) AS closed_requests,

    COUNT(*) FILTER (
        WHERE status <> 'CLOSED'
    ) AS non_closed_requests,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE status <> 'CLOSED'
        ) / COUNT(*),
        2
    ) AS non_closed_percentage,

    ROUND(
        MEDIAN(resolution_hours) FILTER (
            WHERE has_valid_resolution
        ),
        2
    ) AS median_resolution_hours

FROM requests

GROUP BY borough

ORDER BY total_requests DESC;