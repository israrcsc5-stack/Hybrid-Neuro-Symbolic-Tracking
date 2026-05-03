"""
Geometry Utilities for Oriented Bounding Boxes (OBB)
Provides functions for OBB manipulation, IoU computation, and geometric operations.
"""

import numpy as np
from typing import Tuple, List, Union, Optional
import math


def obb_to_corners(
    cx: float, 
    cy: float, 
    w: float, 
    h: float, 
    angle: float
) -> np.ndarray:
    """
    Convert OBB parameters (center, size, angle) to corner points.
    
    The oriented bounding box is defined by its center (cx, cy), width and height,
    and rotation angle. This function computes the four corner points by first
    creating an axis-aligned box centered at origin, then rotating it by the angle,
    and finally translating it to the center position.
    
    Args:
        cx: Center x coordinate
        cy: Center y coordinate
        w: Width of the bounding box
        h: Height of the bounding box
        angle: Rotation angle in radians (counterclockwise from positive x-axis)
    
    Returns:
        numpy array of shape (4, 2) containing the four corner points
        in order: top-left, top-right, bottom-right, bottom-left
    """
    # Half dimensions for computing corners from center
    half_w, half_h = w / 2, h / 2
    
    # Define corners relative to center (before rotation)
    # Order: top-left, top-right, bottom-right, bottom-left
    corners_local = np.array([
        [-half_w, -half_h],
        [half_w, -half_h],
        [half_w, half_h],
        [-half_w, half_h]
    ])
    
    # Create rotation matrix
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rotation_matrix = np.array([
        [cos_a, -sin_a],
        [sin_a, cos_a]
    ])
    
    # Apply rotation and translation
    corners_rotated = corners_local @ rotation_matrix.T
    corners_world = corners_rotated + np.array([cx, cy])
    
    return corners_world


def corners_to_obb(corners: np.ndarray) -> Tuple[float, float, float, float, float]:
    """
    Convert corner points back to OBB parameters.
    
    This function takes four corner points and computes the center, width, height,
    and rotation angle. The algorithm finds the center as the mean of corners,
    then computes the edge vectors to determine orientation and dimensions.
    
    Args:
        corners: numpy array of shape (4, 2) containing the four corner points
    
    Returns:
        Tuple of (cx, cy, w, h, angle) where angle is in radians
    """
    # Compute center as mean of corners
    cx, cy = np.mean(corners, axis=0)
    
    # Compute edge vectors (from corner 0 to 1 and from corner 0 to 3)
    edge1 = corners[1] - corners[0]
    edge2 = corners[3] - corners[0]
    
    # Compute edge lengths
    len1 = np.linalg.norm(edge1)
    len2 = np.linalg.norm(edge2)
    
    # The longer edge defines the width, shorter edge defines height
    if len1 >= len2:
        w, h = len1, len2
        # Angle is the direction of the longer edge
        angle = np.arctan2(edge1[1], edge1[0])
    else:
        w, h = len2, len1
        angle = np.arctan2(edge2[1], edge2[0])
    
    return cx, cy, w, h, angle


def rotate_points(
    points: np.ndarray,
    angle: float,
    center: Optional[Tuple[float, float]] = None
) -> np.ndarray:
    """
    Rotate points around a center.
    
    This function applies a 2D rotation transformation to a set of points.
    If no center is specified, rotation is around the origin (0, 0).
    
    Args:
        points: numpy array of shape (N, 2) containing points to rotate
        angle: Rotation angle in radians (counterclockwise)
        center: Center of rotation as (x, y). Defaults to origin.
    
    Returns:
        numpy array of shape (N, 2) containing rotated points
    """
    if center is None:
        center = (0, 0)
    
    cx, cy = center
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    
    # Translate to origin, rotate, translate back
    translated = points - np.array([cx, cy])
    
    rotation_matrix = np.array([
        [cos_a, -sin_a],
        [sin_a, cos_a]
    ])
    
    rotated = translated @ rotation_matrix.T
    result = rotated + np.array([cx, cy])
    
    return result


def compute_centroid(corners: np.ndarray) -> Tuple[float, float]:
    """
    Compute the centroid of a polygon defined by corner points.
    
    For a bounding box (4 corners), this returns the center point.
    
    Args:
        corners: numpy array of shape (N, 2) containing polygon vertices
    
    Returns:
        Tuple of (cx, cy) representing the centroid coordinates
    """
    return float(np.mean(corners[:, 0])), float(np.mean(corners[:, 1]))


def compute_angle_diff(angle1: float, angle2: float) -> float:
    """
    Compute the smallest angular difference between two angles.
    
    This function handles the wraparound at ±π, returning the smallest
    absolute difference which will be in the range [0, π].
    
    Args:
        angle1: First angle in radians
        angle2: Second angle in radians
    
    Returns:
        Smallest absolute angular difference in radians [0, π]
    """
    diff = angle1 - angle2
    # Normalize to [-π, π]
    while diff > math.pi:
        diff -= 2 * math.pi
    while diff < -math.pi:
        diff += 2 * math.pi
    return abs(diff)


def obb_area(w: float, h: float) -> float:
    """
    Compute the area of an oriented bounding box.
    
    Since the area of a rectangle doesn't depend on orientation,
    this simply returns width times height.
    
    Args:
        w: Width of the bounding box
        h: Height of the bounding box
    
    Returns:
        Area of the bounding box
    """
    return w * h


def polygon_area(corners: np.ndarray) -> float:
    """
    Compute the area of a polygon using the Shoelace formula.
    
    The Shoelace formula computes the signed area of a polygon given its
    vertices in order. We take the absolute value to get the unsigned area.
    
    Args:
        corners: numpy array of shape (N, 2) containing polygon vertices in order
    
    Returns:
        Area of the polygon
    """
    n = len(corners)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += corners[i, 0] * corners[j, 1]
        area -= corners[j, 0] * corners[i, 1]
    return abs(area) / 2.0


def polygon_intersection_area(poly1: np.ndarray, poly2: np.ndarray) -> float:
    """
    Compute the intersection area of two convex polygons.
    
    This uses the Sutherland-Hodgman algorithm to clip one polygon against
    the other, then computes the area of the resulting intersection polygon.
    
    Args:
        poly1: numpy array of shape (N, 2) containing first polygon vertices
        poly2: numpy array of shape (M, 2) containing second polygon vertices
    
    Returns:
        Area of intersection (0 if no intersection)
    """
    def clip_polygon_by_edge(polygon, edge_start, edge_end):
        """Clip polygon by a single edge using Sutherland-Hodgman algorithm."""
        if len(polygon) == 0:
            return []
        
        def inside(point):
            # Check if point is on the inside of the edge
            # Inside is to the left of the edge direction
            return (edge_end[0] - edge_start[0]) * (point[1] - edge_start[1]) - \
                   (edge_end[1] - edge_start[1]) * (point[0] - edge_start[0]) >= 0
        
        def intersection(p1, p2):
            # Compute intersection of line segment p1-p2 with edge
            dc = np.array([edge_end[0] - edge_start[0], edge_end[1] - edge_start[1]])
            dp = np.array([p2[0] - p1[0], p2[1] - p1[1]])
            
            n1 = (edge_end[0] - edge_start[0]) * (edge_start[1] - p1[1]) - \
                 (edge_end[1] - edge_start[1]) * (edge_start[0] - p1[0])
            n2 = dp[0] * dc[1] - dp[1] * dc[0]
            
            if abs(n2) < 1e-10:
                return p1  # Parallel lines, return original point
            
            t = n1 / n2
            return np.array([p1[0] + t * dp[0], p1[1] + t * dp[1]])
        
        clipped = []
        for i in range(len(polygon)):
            current = polygon[i]
            next_p = polygon[(i + 1) % len(polygon)]
            
            current_inside = inside(current)
            next_inside = inside(next_p)
            
            if current_inside:
                clipped.append(current)
                if not next_inside:
                    clipped.append(intersection(current, next_p))
            elif next_inside:
                clipped.append(intersection(current, next_p))
        
        return clipped
    
    # Start with poly1 as the subject polygon
    clipped = list(poly1)
    
    # Clip against each edge of poly2
    for i in range(len(poly2)):
        if len(clipped) == 0:
            return 0.0
        edge_start = poly2[i]
        edge_end = poly2[(i + 1) % len(poly2)]
        clipped = clip_polygon_by_edge(clipped, edge_start, edge_end)
    
    if len(clipped) < 3:
        return 0.0
    
    return polygon_area(np.array(clipped))


def obb_iou(
    obb1: Union[Tuple, np.ndarray],
    obb2: Union[Tuple, np.ndarray],
    format: str = "cxcywha"
) -> float:
    """
    Compute Intersection over Union (IoU) for two oriented bounding boxes.
    
    This function first converts the OBBs to corner points, then uses polygon
    intersection to compute the IoU. The IoU is defined as the intersection area
    divided by the union area, which is the sum of individual areas minus
    the intersection.
    
    Args:
        obb1: First OBB, format depends on 'format' parameter
        obb2: Second OBB, format depends on 'format' parameter
        format: OBB format, one of:
            - "cxcywha": (cx, cy, w, h, angle) center, size, angle
            - "corners": (4, 2) array of corner points
            - "xyxyxyxy": (x1, y1, x2, y2, x3, y3, x4, y4) flattened corners
    
    Returns:
        IoU value in range [0, 1]
    """
    # Convert to corners
    if format == "cxcywha":
        corners1 = obb_to_corners(*obb1)
        corners2 = obb_to_corners(*obb2)
    elif format == "corners":
        corners1 = np.array(obb1)
        corners2 = np.array(obb2)
    elif format == "xyxyxyxy":
        corners1 = np.array(obb1).reshape(4, 2)
        corners2 = np.array(obb2).reshape(4, 2)
    else:
        raise ValueError(f"Unknown format: {format}")
    
    # Compute areas
    area1 = polygon_area(corners1)
    area2 = polygon_area(corners2)
    
    # Compute intersection
    intersection = polygon_intersection_area(corners1, corners2)
    
    # Compute union
    union = area1 + area2 - intersection
    
    if union < 1e-10:
        return 0.0
    
    return intersection / union


def obb_iou_batch(
    obbs1: np.ndarray,
    obbs2: np.ndarray,
    format: str = "cxcywha"
) -> np.ndarray:
    """
    Compute pairwise IoU matrix for two sets of OBBs.
    
    This function computes the IoU between every pair of OBBs from the two sets,
    producing an (N, M) matrix where N is the size of obbs1 and M is the size of obbs2.
    
    Args:
        obbs1: First set of OBBs, shape (N, 5) for cxcywha format or (N, 4, 2) for corners
        obbs2: Second set of OBBs, shape (M, 5) for cxcywha format or (M, 4, 2) for corners
        format: OBB format, same as obb_iou
    
    Returns:
        IoU matrix of shape (N, M)
    """
    n = len(obbs1)
    m = len(obbs2)
    iou_matrix = np.zeros((n, m))
    
    for i in range(n):
        for j in range(m):
            iou_matrix[i, j] = obb_iou(obbs1[i], obbs2[j], format=format)
    
    return iou_matrix


def obb_distance(
    obb1: Tuple[float, ...],
    obb2: Tuple[float, ...],
    format: str = "cxcywha"
) -> float:
    """
    Compute the Euclidean distance between OBB centers.
    
    This provides a simple distance metric that doesn't account for rotation
    or size, useful for quick proximity checks.
    
    Args:
        obb1: First OBB in specified format
        obb2: Second OBB in specified format
        format: OBB format
    
    Returns:
        Euclidean distance between centers
    """
    if format == "cxcywha":
        c1 = np.array([obb1[0], obb1[1]])
        c2 = np.array([obb2[0], obb2[1]])
    elif format == "corners" or format == "xyxyxyxy":
        if format == "xyxyxyxy":
            corners1 = np.array(obb1).reshape(4, 2)
            corners2 = np.array(obb2).reshape(4, 2)
        else:
            corners1 = np.array(obb1)
            corners2 = np.array(obb2)
        c1 = np.mean(corners1, axis=0)
        c2 = np.mean(corners2, axis=0)
    else:
        raise ValueError(f"Unknown format: {format}")
    
    return float(np.linalg.norm(c1 - c2))


def normalize_angle(angle: float) -> float:
    """
    Normalize angle to the range [-π, π].
    
    Args:
        angle: Angle in radians
    
    Returns:
        Normalized angle in radians, in range [-π, π]
    """
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


def obb_giou(
    obb1: Tuple[float, ...],
    obb2: Tuple[float, ...],
    format: str = "cxcywha"
) -> float:
    """
    Compute Generalized IoU (GIoU) for two oriented bounding boxes.
    
    GIoU extends IoU by considering the smallest enclosing box, providing
    a better gradient signal when boxes don't overlap.
    GIoU = IoU - (|C - A ∪ B| / |C|) where C is the smallest enclosing box.
    
    Args:
        obb1: First OBB in specified format
        obb2: Second OBB in specified format
        format: OBB format
    
    Returns:
        GIoU value in range [-1, 1]
    """
    # Get corners
    if format == "cxcywha":
        corners1 = obb_to_corners(*obb1)
        corners2 = obb_to_corners(*obb2)
    elif format == "corners":
        corners1 = np.array(obb1)
        corners2 = np.array(obb2)
    elif format == "xyxyxyxy":
        corners1 = np.array(obb1).reshape(4, 2)
        corners2 = np.array(obb2).reshape(4, 2)
    else:
        raise ValueError(f"Unknown format: {format}")
    
    # Compute areas
    area1 = polygon_area(corners1)
    area2 = polygon_area(corners2)
    
    # Compute intersection
    intersection = polygon_intersection_area(corners1, corners2)
    union = area1 + area2 - intersection
    
    if union < 1e-10:
        return 0.0
    
    iou = intersection / union
    
    # Compute smallest enclosing box (axis-aligned for simplicity)
    all_corners = np.vstack([corners1, corners2])
    min_xy = np.min(all_corners, axis=0)
    max_xy = np.max(all_corners, axis=0)
    enclosing_area = (max_xy[0] - min_xy[0]) * (max_xy[1] - min_xy[1])
    
    if enclosing_area < 1e-10:
        return iou
    
    giou = iou - (enclosing_area - union) / enclosing_area
    
    return giou


def size_similarity(
    size1: Tuple[float, float],
    size2: Tuple[float, float]
) -> float:
    """
    Compute size similarity between two bounding boxes.
    
    This metric measures how similar two boxes are in terms of area,
    returning a value between 0 (completely different) and 1 (identical).
    
    Args:
        size1: (width, height) of first box
        size2: (width, height) of second box
    
    Returns:
        Size similarity in range [0, 1]
    """
    area1 = size1[0] * size1[1]
    area2 = size2[0] * size2[1]
    
    if area1 < 1e-10 or area2 < 1e-10:
        return 0.0
    
    # Use area IoU: min_area / max_area
    return min(area1, area2) / max(area1, area2)
