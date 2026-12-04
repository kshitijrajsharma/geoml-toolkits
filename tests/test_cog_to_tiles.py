import mercantile
import numpy as np
import pytest
import rasterio
from rasterio.errors import RasterBlockError
from rasterio.transform import from_bounds

from geomltoolkits.raster.cog import cog_to_tiles

TILE = mercantile.Tile(x=1000, y=1000, z=18)


@pytest.fixture
def cog(tmp_path):
    bounds = mercantile.xy_bounds(TILE)
    path = tmp_path / "source.tif"
    profile = {"driver": "GTiff", "width": 64, "height": 64, "count": 3, "dtype": "uint8"}
    profile |= {"crs": "EPSG:3857", "transform": from_bounds(*bounds, 64, 64)}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.full((3, 64, 64), 200, dtype="uint8"))
    return path


def test_tiles_are_rendered_at_the_tile_size(cog, tmp_path):
    inset = mercantile.bounds(TILE)
    bbox = (inset.west + 1e-6, inset.south + 1e-6, inset.east - 1e-6, inset.north - 1e-6)

    out = cog_to_tiles(cog, TILE.z, tmp_path / "tiles", bbox_4326=bbox, tile_size=512)

    with rasterio.open(out / str(TILE.z) / str(TILE.x) / f"{TILE.y}.tif") as tile:
        assert (tile.width, tile.height) == (512, 512)
        assert tile.bounds == pytest.approx(tuple(mercantile.xy_bounds(TILE)))


def test_a_tile_size_that_is_not_a_block_size_is_refused(cog, tmp_path):
    with pytest.raises(RasterBlockError, match="multiples of 16"):
        cog_to_tiles(cog, TILE.z, tmp_path / "tiles", tile_size=100)
