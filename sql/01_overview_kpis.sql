-- NYC 311: Overall service request KPIs

SELECT
    COUNT(*) AS total_requests,

    COUNT(DISTINCT unique_key) AS unique_requests,

    COUNT(DISTINCT complaint_type) AS complaint_categories,

    COUNT(DISTINCT agency) AS total_agencies,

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

    COUNT(*) FILTER (
        WHERE has_valid_resolution
    ) AS eligible_resolution_requests,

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
    ) AS mean_resolution_hours

FROM requests;