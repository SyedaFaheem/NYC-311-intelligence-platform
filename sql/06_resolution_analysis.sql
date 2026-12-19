-- NYC 311: Resolution duration statistics

WITH resolution_requests AS (

    SELECT resolution_hours

    FROM requests

    WHERE has_valid_resolution

)

SELECT
    COUNT(*) AS eligible_requests,

    ROUND(MIN(resolution_hours), 2)
        AS minimum_hours,

    ROUND(AVG(resolution_hours), 2)
        AS mean_hours,

    ROUND(MEDIAN(resolution_hours), 2)
        AS median_hours,

    ROUND(STDDEV_SAMP(resolution_hours), 2)
        AS standard_deviation_hours,

    ROUND(QUANTILE_CONT(resolution_hours, 0.25), 2)
        AS p25_hours,

    ROUND(QUANTILE_CONT(resolution_hours, 0.75), 2)
        AS p75_hours,

    ROUND(QUANTILE_CONT(resolution_hours, 0.90), 2)
        AS p90_hours,

    ROUND(QUANTILE_CONT(resolution_hours, 0.95), 2)
        AS p95_hours,

    ROUND(QUANTILE_CONT(resolution_hours, 0.99), 2)
        AS p99_hours,

    ROUND(MAX(resolution_hours), 2)
        AS maximum_hours,

    ROUND(SKEWNESS(resolution_hours), 4)
        AS skewness,

    COUNT(*) FILTER (
        WHERE resolution_hours = 0
    ) AS zero_duration_requests,

    COUNT(*) FILTER (
        WHERE resolution_hours > 30 * 24
    ) AS over_30_days,

    COUNT(*) FILTER (
        WHERE resolution_hours > 365 * 24
    ) AS over_365_days

FROM resolution_requests;