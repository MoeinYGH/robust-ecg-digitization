"""Locate and rectify an ECG sheet using a center-point SAM2 prompt."""

from __future__ import annotations

import logging

import cv2
import numpy as np
import numpy.typing as npt
from ultralytics import SAM

logger = logging.getLogger(__name__)


class DocumentSegmenter:
    """
    Isolate an ECG sheet from an arbitrary background using SAM2 and
    perspective-correct it.

    If a reliable paper boundary cannot be recovered, the original image
    is returned unchanged so the rest of the ECG pipeline can continue.
    """

    def __init__(
        self,
        weight_path: str = "sam2.1_b.pt",
        corner_approx_epsilon_frac: float = 0.02,
        max_coverage_threshold: float = 0.85,
        border_margin_frac: float = 0.03,
        min_output_area_frac: float = 0.02,
        min_mask_area_frac: float = 0.04,
        partial_border_bbox_threshold: float = 0.55,
        min_quad_to_mask_area_ratio: float = 0.70,
        max_quad_to_mask_area_ratio: float = 1.60,
    ) -> None:
        self.model = SAM(weight_path)

        # Retained for callers that provide the original corner approximation setting.
        self.corner_approx_epsilon_frac = corner_approx_epsilon_frac

        self.max_coverage_threshold = max_coverage_threshold

        self.border_margin_frac = border_margin_frac

        self.min_output_area_frac = min_output_area_frac

        self.min_mask_area_frac = min_mask_area_frac

        self.partial_border_bbox_threshold = partial_border_bbox_threshold

        self.min_quad_to_mask_area_ratio = min_quad_to_mask_area_ratio
        self.max_quad_to_mask_area_ratio = max_quad_to_mask_area_ratio

    # Geometry helpers

    @staticmethod
    def _order_points(
        pts: npt.NDArray[np.float32],
    ) -> npt.NDArray[np.float32]:
        """
        Return four points in this order:

            top-left
            top-right
            bottom-right
            bottom-left
        """

        pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)

        cx = float(np.mean(pts[:, 0]))
        cy = float(np.mean(pts[:, 1]))

        angles = np.arctan2(
            pts[:, 1] - cy,
            pts[:, 0] - cx,
        )

        sorted_pts = pts[np.argsort(angles)]

        sums = sorted_pts[:, 0] + sorted_pts[:, 1]
        start_idx = int(np.argmin(sums))

        rect = np.roll(
            sorted_pts,
            shift=-start_idx,
            axis=0,
        )

        return rect.astype(np.float32)

    # SAM mask guard

    def _is_already_full_frame(
        self,
        image: npt.NDArray[np.uint8],
        mask: npt.NDArray[np.uint8],
    ) -> tuple[bool, str]:
        """
        Decide whether attempting document perspective extraction would be
        unsafe/unnecessary.

        IMPORTANT:
        This uses GEOMETRY ONLY.

        It intentionally does NOT inspect HSV brightness/saturation outside
        the SAM mask. A beige wall, gray desk, white table, bedsheet, etc.
        can look "paper-like" in HSV and must not cause a valid SAM mask to
        be rejected.
        """

        h, w = image.shape[:2]
        total_area = float(h * w)

        mask_area = float(np.count_nonzero(mask))
        mask_area_frac = mask_area / max(total_area, 1.0)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            return True, "no valid contours found in SAM mask"

        largest_contour = max(
            contours,
            key=cv2.contourArea,
        )

        contour_area = float(cv2.contourArea(largest_contour))
        contour_area_frac = contour_area / max(total_area, 1.0)

        x, y, bw, bh = cv2.boundingRect(largest_contour)

        bbox_area_frac = float(bw * bh) / max(total_area, 1.0)

        margin_x = w * self.border_margin_frac
        margin_y = h * self.border_margin_frac

        touches_left = x <= margin_x
        touches_right = (x + bw) >= (w - margin_x)
        touches_top = y <= margin_y
        touches_bottom = (y + bh) >= (h - margin_y)

        edges_touched = sum(
            (
                touches_left,
                touches_right,
                touches_top,
                touches_bottom,
            )
        )

        center_inside = bool(mask[h // 2, w // 2] > 0)

        logger.debug(
            "Guard: "
            f"mask_area_frac={mask_area_frac:.4f}, "
            f"contour_area_frac={contour_area_frac:.4f}, "
            f"bbox_area_frac={bbox_area_frac:.4f}, "
            f"edges_touched={edges_touched} "
            f"(L={int(touches_left)},"
            f"R={int(touches_right)},"
            f"T={int(touches_top)},"
            f"B={int(touches_bottom)}), "
            f"center_inside={int(center_inside)}, "
            f"bbox=({x},{y},{bw},{bh}), "
            f"image=({w}x{h})"
        )

        # A small center-prompt mask may capture a waveform or fold instead of the sheet.

        if mask_area_frac < self.min_mask_area_frac:
            return True, (
                "SAM mask is too small to represent the document "
                f"({mask_area_frac:.1%} < "
                f"{self.min_mask_area_frac:.1%})"
            )

        if mask_area_frac >= 0.97:
            return True, ("SAM mask covers essentially the entire image " f"({mask_area_frac:.1%})")

        # Contact with three edges provides evidence that the sheet already fills the frame.

        if mask_area_frac >= self.max_coverage_threshold and edges_touched >= 3:
            return True, (
                "SAM mask already fills most of the frame "
                f"({mask_area_frac:.1%}) and touches "
                f"{edges_touched} image borders"
            )

        # A large mask exiting through a single corner can be a shadow.

        adjacent_corner_only = (
            (touches_left and touches_top and not touches_right and not touches_bottom)
            or (touches_top and touches_right and not touches_bottom and not touches_left)
            or (touches_right and touches_bottom and not touches_left and not touches_top)
            or (touches_bottom and touches_left and not touches_top and not touches_right)
        )

        if adjacent_corner_only and bbox_area_frac >= self.partial_border_bbox_threshold:
            return True, (
                "SAM mask exits through exactly one image corner "
                f"and has a large bounding box "
                f"({bbox_area_frac:.1%} of image)"
            )

        return False, "valid isolated document mask"

    # Main segmentation

    def __call__(
        self,
        image: npt.NDArray[np.uint8],
    ) -> npt.NDArray[np.uint8]:
        """
        Args:
            image:
                BGR uint8 image with shape (H, W, 3).

        Returns:
            Perspective-corrected document image.

            If document segmentation/corner recovery is unreliable, returns
            the original image unchanged.
        """

        if image is None:
            raise ValueError("DocumentSegmenter received image=None")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("DocumentSegmenter expects a BGR image with shape " f"(H, W, 3), got {image.shape}")

        image = np.ascontiguousarray(image)

        h, w = image.shape[:2]

        if h <= 1 or w <= 1:
            logger.debug("Using the original image: invalid input dimensions " f"{w}x{h}")
            return image

        original_area = float(h * w)

        # Prompt SAM2 at the center of the image.

        center_x = w // 2
        center_y = h // 2

        try:
            results = self.model(
                image,
                points=[[center_x, center_y]],
                labels=[1],
                verbose=False,
            )
        except Exception as exc:
            logger.warning("Using the original image after SAM2 inference failed: %s", exc)
            return image

        if not results:
            logger.debug("Using the original image: SAM2 returned no results")
            return image

        result = results[0]

        if result.masks is None or result.masks.data is None or len(result.masks.data) == 0:
            logger.debug("Using the original image: " "SAM2 returned no segmentation masks")
            return image

        mask_tensor = result.masks.data[0]

        mask = mask_tensor.detach().cpu().numpy()

        mask = (mask > 0.5).astype(np.uint8) * 255

        # Resize the binary mask to the input image coordinates.
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(
                mask,
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )

        should_skip, reason = self._is_already_full_frame(
            image,
            mask,
        )

        if should_skip:
            logger.debug("Using the original image " f"(geometry guard): {reason} " "-> returning original image")
            return image

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            logger.debug("Using the original image: " "SAM mask contains no contours")
            return image

        contour_areas = [float(cv2.contourArea(contour)) for contour in contours]

        largest_idx = int(np.argmax(contour_areas))

        largest_contour = contours[largest_idx]
        largest_contour_area = contour_areas[largest_idx]

        total_contour_area = float(sum(contour_areas))

        logger.debug(
            "Contour: "
            f"count={len(contours)}, "
            f"largest_area={largest_contour_area:.1f} "
            f"({largest_contour_area / original_area:.4f} of image), "
            f"sum_area={total_contour_area:.1f} "
            f"({total_contour_area / original_area:.4f} of image), "
            f"largest/share="
            f"{largest_contour_area / max(total_contour_area, 1.0):.3f}"
        )

        if largest_contour_area <= 0:
            logger.debug("Using the original image: " "largest SAM contour has zero area")
            return image

        # The convex hull bridges gaps from folds or jagged mask boundaries.

        hull = cv2.convexHull(largest_contour)

        hull_area = float(cv2.contourArea(hull))

        if hull_area <= 0:
            logger.debug("Using the original image: " "convex hull has zero area")
            return image

        perimeter = float(cv2.arcLength(hull, True))

        if perimeter <= 0:
            logger.debug("Using the original image: " "convex hull has zero perimeter")
            return image

        # Increase the approximation tolerance until the contour yields four corners.

        box: npt.NDArray[np.float32] | None = None
        selected_eps: float | None = None

        vertex_hist: dict[int, int] = {}

        for eps in np.linspace(
            0.01,
            0.15,
            100,
        ):
            approx = cv2.approxPolyDP(
                hull,
                float(eps) * perimeter,
                True,
            )

            num_vertices = len(approx)

            vertex_hist[num_vertices] = vertex_hist.get(num_vertices, 0) + 1

            if num_vertices == 4 and cv2.isContourConvex(approx):
                candidate = approx.reshape(4, 2).astype(np.float32)

                candidate_area = float(abs(cv2.contourArea(candidate)))

                if candidate_area > 0:
                    box = candidate
                    selected_eps = float(eps)
                    break

        geometry_source = "approxPolyDP"

        if box is None:
            logger.debug("" "could not obtain exactly four convex corners; " "falling back to minAreaRect")

            geometry_source = "minAreaRect"

            rotated_rect = cv2.minAreaRect(hull)

            box = cv2.boxPoints(rotated_rect).astype(np.float32)

        logger.debug(
            "Polygon: "
            f"hull_area={hull_area:.1f} "
            f"({hull_area / original_area:.4f} of image), "
            f"hull_perimeter={perimeter:.1f}, "
            f"source={geometry_source}, "
            f"selected_eps={selected_eps}, "
            f"vertex_hist={dict(sorted(vertex_hist.items()))}"
        )

        rect = self._order_points(box)

        tl, tr, br, bl = rect

        quad_area = float(abs(cv2.contourArea(rect)))

        quad_to_hull_ratio = quad_area / hull_area if hull_area > 0 else 0.0

        logger.debug(
            "Geometry: "
            f"quad_area={quad_area:.1f} "
            f"({quad_area / original_area:.4f} of image), "
            f"quad/hull={quad_to_hull_ratio:.3f}, "
            f"corners={np.round(rect, 1).tolist()}"
        )

        # Compare the quadrilateral area with the mask hull area.

        if not (self.min_quad_to_mask_area_ratio <= quad_to_hull_ratio <= self.max_quad_to_mask_area_ratio):
            logger.debug(
                "Using the original image: "
                "quadrilateral is inconsistent with SAM hull "
                f"(quad/hull={quad_to_hull_ratio:.3f}, expected "
                f"{self.min_quad_to_mask_area_ratio:.2f}.."
                f"{self.max_quad_to_mask_area_ratio:.2f}) "
                "-> returning original image"
            )
            return image

        width_bottom = float(np.linalg.norm(br - bl))

        width_top = float(np.linalg.norm(tr - tl))

        height_right = float(np.linalg.norm(br - tr))

        height_left = float(np.linalg.norm(bl - tl))

        max_width = max(
            int(round(width_bottom)),
            int(round(width_top)),
        )

        max_height = max(
            int(round(height_right)),
            int(round(height_left)),
        )

        logger.debug(
            "Transform: "
            f"sides=("
            f"top={width_top:.1f}, "
            f"right={height_right:.1f}, "
            f"bottom={width_bottom:.1f}, "
            f"left={height_left:.1f}), "
            f"output={max_width}x{max_height}, "
            f"aspect="
            f"{max_width / max(max_height, 1):.3f}"
        )

        if max_width <= 1 or max_height <= 1:
            logger.debug(
                "Using the original image: " "invalid perspective output dimensions " f"{max_width}x{max_height}"
            )
            return image

        derived_area = float(max_width * max_height)

        derived_area_frac = derived_area / original_area

        if derived_area_frac < self.min_output_area_frac:
            logger.debug(
                "Using the original image: "
                "derived perspective output is implausibly small "
                f"({derived_area_frac:.1%} of original; minimum "
                f"{self.min_output_area_frac:.1%})"
            )
            return image

        destination = np.array(
            [
                [0, 0],
                [max_width - 1, 0],
                [max_width - 1, max_height - 1],
                [0, max_height - 1],
            ],
            dtype=np.float32,
        )

        transform = cv2.getPerspectiveTransform(
            rect,
            destination,
        )

        warped_paper = cv2.warpPerspective(
            image,
            transform,
            (max_width, max_height),
        )

        if warped_paper.size == 0:
            logger.debug("Using the original image: " "cv2.warpPerspective returned an empty image")
            return image

        logger.debug(
            ""
            f"paper extracted -> {max_width}x{max_height}, "
            f"area={derived_area_frac:.1%} of input, "
            f"quad/hull={quad_to_hull_ratio:.3f}"
        )

        return warped_paper
