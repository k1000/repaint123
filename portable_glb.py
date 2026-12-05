"""Self-contained GLB 2.0 export with one PNG texture; no CUDA/OpenCV required."""

import io
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image


def write_glb(mesh, path):
    def array(tensor, dtype):
        return tensor.detach().cpu().numpy().astype(dtype)

    vertices = array(mesh.v, np.float32)
    normals = array(mesh.vn, np.float32)
    uv = array(mesh.vt, np.float32)
    faces = array(mesh.f, np.int64)
    normal_faces = array(mesh.fn if mesh.fn is not None else mesh.f, np.int64)
    uv_faces = array(mesh.ft if mesh.ft is not None else mesh.f, np.int64)
    for name, value, width in [("vertices", vertices, 3), ("normals", normals, 3), ("uv", uv, 2), ("faces", faces, 3)]:
        if value.ndim != 2 or value.shape[1] != width or not len(value) or not np.isfinite(value).all():
            raise ValueError(f"invalid GLB {name}")
    if uv_faces.shape != faces.shape or normal_faces.shape != faces.shape:
        raise ValueError("GLB face, normal and UV index arrays must match")
    for name, indices, values in [("vertex", faces, vertices), ("normal", normal_faces, normals), ("UV", uv_faces, uv)]:
        if indices.min() < 0 or indices.max() >= len(values):
            raise ValueError(f"GLB {name} index out of bounds")
    # glTF uses one shared index for position, normal and UV. Split only at
    # seams rather than mutating the source mesh or discarding face UV indices.
    corners = np.stack([faces, normal_faces, uv_faces], -1).reshape(-1, 3)
    unique, indices = np.unique(corners, axis=0, return_inverse=True)
    vertices, normals, uv = vertices[unique[:, 0]], normals[unique[:, 1]], uv[unique[:, 2]]
    pixels = array(mesh.albedo, np.float32)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or not np.isfinite(pixels).all():
        raise ValueError("GLB texture must be a finite RGB image")
    image = io.BytesIO()
    Image.fromarray(np.round(np.clip(pixels, 0, 1)*255).astype(np.uint8)).save(image, format="PNG")
    binary = bytearray()
    views, accessors = [], []

    def append(blob, target=None):
        binary.extend(b"\x00" * (-len(binary) % 4))
        view = dict(buffer=0, byteOffset=len(binary), byteLength=len(blob))
        if target is not None:
            view["target"] = target
        views.append(view)
        binary.extend(blob)
        return len(views)-1

    def accessor(values, kind, component, target):
        view = append(values.tobytes(), target)
        flattened = values.reshape(len(values), -1)
        accessors.append(dict(bufferView=view, componentType=component,
                              count=len(values), type=kind,
                              min=flattened.min(0).tolist(), max=flattened.max(0).tolist()))
        return len(accessors)-1

    index = accessor(indices.astype("<u4"), "SCALAR", 5125, 34963)
    position = accessor(vertices.astype("<f4"), "VEC3", 5126, 34962)
    normal = accessor(normals.astype("<f4"), "VEC3", 5126, 34962)
    texcoord = accessor(uv.astype("<f4"), "VEC2", 5126, 34962)
    image_view = append(image.getvalue())
    doc = dict(
        asset=dict(version="2.0", generator="Repaint123 portable mesh exporter"),
        scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
        meshes=[dict(primitives=[dict(attributes=dict(POSITION=position, NORMAL=normal, TEXCOORD_0=texcoord), indices=index, material=0, mode=4)])],
        materials=[dict(name="Surface", doubleSided=True, pbrMetallicRoughness=dict(
            baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1))],
        textures=[dict(sampler=0, source=0)],
        samplers=[dict(magFilter=9729, minFilter=9729, wrapS=10497, wrapT=10497)],
        images=[dict(bufferView=image_view, mimeType="image/png")],
        buffers=[dict(byteLength=len(binary))], bufferViews=views, accessors=accessors,
    )
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary.extend(b"\x00" * (-len(binary) % 4))
    total = 12 + 8 + len(text) + 8 + len(binary)
    result = struct.pack("<4sII", b"glTF", 2, total)
    result += struct.pack("<I4s", len(text), b"JSON") + text
    result += struct.pack("<I4s", len(binary), b"BIN\x00") + binary
    Path(path).write_bytes(result)
