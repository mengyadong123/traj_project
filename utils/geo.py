import math
import numpy as np

# 常量写这里
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)
R_EARTH_AVG_KM = 6371.0

def geodetic_to_ecef(lat_deg, lon_deg, h_m):
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    N = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_lat * sin_lat)
    x = (N + h_m) * cos_lat * math.cos(lon)
    y = (N + h_m) * cos_lat * math.sin(lon)
    z = (N * (1 - WGS84_E2) + h_m) * sin_lat
    return np.array([x, y, z], dtype=float)


def ecef_to_geodetic(x, y, z):
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    for _ in range(6):
        sin_lat = math.sin(lat)
        N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        h = p / math.cos(lat) - N
        lat = math.atan2(z, p * (1.0 - WGS84_E2 * (N / (N + h))))
    sin_lat = math.sin(lat)
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    h = p / math.cos(lat) - N
    return math.degrees(lat), math.degrees(lon), h


def angular_distance(lat1, lon1, lat2, lon2):
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * math.asin(min(1.0, math.sqrt(a)))


def bearing(lat1, lon1, lat2, lon2):
    dlon = lon2 - lon1
    y = math.sin(dlon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return math.atan2(y, x)


def great_circle_path(lon1, lat1, lon2, lat2, ratios):
    def ll_to_vec(lon, lat):
        lon_r = math.radians(lon)
        lat_r = math.radians(lat)
        return np.array([
            math.cos(lat_r) * math.cos(lon_r),
            math.cos(lat_r) * math.sin(lon_r),
            math.sin(lat_r)
        ], dtype=float)

    v1 = ll_to_vec(lon1, lat1)
    v2 = ll_to_vec(lon2, lat2)
    dot = np.clip(np.dot(v1, v2), -1.0, 1.0)
    sigma = math.acos(dot)

    lons = []
    lats = []
    if sigma < 1e-9:
        lons = [lon1] * len(ratios)
        lats = [lat1] * len(ratios)
        return np.array(lons), np.array(lats)

    sin_sigma = math.sin(sigma)
    for f in ratios:
        if f < -0.5:
            f = -0.5
        if f > 2.0:
            f = 2.0
        A = math.sin((1 - f) * sigma) / sin_sigma
        B = math.sin(f * sigma) / sin_sigma
        v = A * v1 + B * v2
        v = v / np.linalg.norm(v)
        lat = math.degrees(math.asin(v[2]))
        lon = math.degrees(math.atan2(v[1], v[0]))
        lons.append(lon)
        lats.append(lat)
    return np.array(lons), np.array(lats)


def move_latlon(lon, lat, norm_vec, offset_km):
    lat1_rad = math.radians(lat)
    lon1_rad = math.radians(lon)
    bearing_rad = math.atan2(norm_vec[0], norm_vec[1])
    d_rad = offset_km / R_EARTH_AVG_KM
    lat2_rad = math.asin(math.sin(lat1_rad) * math.cos(d_rad) +
                         math.cos(lat1_rad) * math.sin(d_rad) * math.cos(bearing_rad))
    if abs(math.cos(lat1_rad)) < 1e-12 and d_rad != 0:
        lon2_rad = lon1_rad + bearing_rad if lat1_rad > 0 else lon1_rad - bearing_rad
    else:
        lon2_rad = lon1_rad + math.atan2(math.sin(bearing_rad) * math.sin(d_rad) * math.cos(lat1_rad),
                                         math.cos(d_rad) - math.sin(lat1_rad) * math.sin(lat2_rad))
    return math.degrees(lon2_rad), math.degrees(lat2_rad)
