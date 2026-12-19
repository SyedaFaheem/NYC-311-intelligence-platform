-- NYC 311: Agency workload and resolution performance

SELECT
    agency,

    COUNT(*) AS total_requests,

    COUNT(*) FILTER (
        WHERE has_valid_resolution
    ) AS eligible_requests,

    ROUND(
        MEDIAN(resolution_hours) FILTER (
            WHERE has_valid_resolution
        ),
        2
    ) AS median_resolution_hours,

    ROUND(
        AVG(resolution_hours) FILTER (
            WHERE has_valid_resolution
        ),
        2
    ) AS mean_resolution_hours,

    ROUND(
        QUANTILE_CONT(resolution_hours, 0.90)
        FILTER (WHERE has_valid_resolution),
        2
    ) AS p90_resolution_hours,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE has_valid_resolution
              AND resolution_hours <= 24
        )
        / NULLIF(
            COUNT(*) FILTER (
                WHERE has_valid_resolution
            ),
            0
        ),
        2
    ) AS resolved_within_24h_percentage

FROM requests

GROUP BY agency

ORDER BY total_requests DESC;