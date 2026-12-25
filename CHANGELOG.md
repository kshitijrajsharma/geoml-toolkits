## 2.1.5 (2026-12-25)

### Fix

- **tms**: skip tiles answered with HTTP 204

## 2.1.4 (2026-12-21)

### Fix

- **query**: fix osm query

## 2.1.3 (2026-12-04)

### Fix

- **tilesize**: fix tilesize to dynamic

## 2.1.2 (2026-10-15)

### Fix

- **download**: add try except ; add timeout

## 2.1.1 (2026-10-14)

### Fix

- **stwithin**: add feature of stiwthin

## 2.1.0 (2026-05-05)

### Feat

- **filters**: add filter override to the download osm data request

## 2.0.2 (2026-03-31)

### Fix

- **bands**: clip 3 bands

## 2.0.1 (2026-03-30)

### Fix

- **georeference**: fixes crs issue in patch

## 2.0.0 (2026-03-30)

### Fix

- **docs**: fixes doc cli versions
- **lock**: fixes uv lock with new deps
- **tests**: remove redundant assertion in polygon validation test
- **validate**: fixes geom validation on the utils

### Refactor

- **logging**: refactor logging and common utils

## 0.4.2 (2025-09-25)

### Fix

- **validation**: fixes bug on  geojson features

## 0.4.1 (2025-08-03)

### Fix

- **bing**: fixes support of bing and esri images

## 0.4.0 (2025-07-29)

### Feat

- **tile**: add support for multiple tile formats

## 0.3.9 (2025-07-09)

### Fix

- **burn**: fixes burn value of rasterization for splitted features

## 0.3.8 (2025-07-08)

### Fix

- **espg**: 4326 output

## 0.3.7 (2025-07-06)

### Fix

- **consistency-in-inputs-of-functions**: adds explainable param of the funtion , also exposes the two internal param for the orthogonalization into the vectorizemasks param

## 0.3.6 (2025-05-24)

### Fix

- **extension**: fixes png not being available to the extension

## 0.3.5 (2025-05-22)

### Fix

- **tqdm**: bump tqdm version

## 0.3.4 (2025-05-22)

### Fix

- **compatibility**: adds pillow compability on the pillow

## 0.3.3 (2025-05-21)

### Fix

- **python**: bumps python version
- **workflow**: update uv setup step to use version 6 and streamline Python installation

## 0.3.2 (2025-05-21)

### Fix

- **shapely-version**: downgrade shapely , support smaller version

## 0.3.1 (2025-05-21)

### Fix

- **shapely**: support old version of shapely
- **workflow**: remove redundant group flags in dependency sync step

## 0.3.0 (2025-05-12)

### Feat

- **uv-support**: removes poetry and adds uv

### Fix

- **workflow**: adjust job strategy and permissions in test workflow

## 0.2.0 (2025-05-07)

### Feat

- **tile**: enhance tile fetching and URL handling; support TileJSON and improved georeferencing

### Fix

- **tms**: adds multiple tms support and fixes for the negative xyz server to download

## 0.1.6 (2025-03-25)

### Fix

- **size**: fixes filesize to be hardcoded in tiles

## 0.1.5 (2025-03-25)

### Fix

- **refact**: debug statement

## 0.1.4 (2025-03-25)

### Fix

- **dir**: fix new dir if there is in tmp

## 0.1.3 (2025-03-25)

### Fix

- **typo**: fixes mistakely removen function

## 0.1.2 (2025-03-25)

### Fix

- **edge**: fixes edge artifacts during georeferencing

## 0.1.1 (2025-03-24)

### Fix

- **georef**: adds tile georeferencing
- **consistency**: adds consistency on the crs
- **crs**: adds support for 3857
- **cmd**: update description for GeoTIFF to GeoJSON conversion

## 0.1.0 (2025-03-24)

### Feat

- **vectorizer**: adds vectorizer using potrace and orthogonalization
- **regularizer**: import VectorizeMasks from app module
- **regularizer**: add area filtering and optional orthogonalization to GeoJSON processing
- **regularizer**: add script to convert GeoTIFF to BMP and update GeoJSON
- **regularizer**: add SVG to GeoJSON conversion script
- **utils**: add function to merge raster files into a single output
- **downloader**: implement TMS downloader and update usage examples

### Refactor

- **ci**: adds pillow
- **regularizer**: move orthogonalize_gdf import to app module
- **regularizer**: clean up logging configuration and fix geometry type check
- **regularizer**: remove unused SVG and Potrace conversion scripts

## 0.0.2 (2025-01-23)

### Fix

- **osm**: added split feature on labels
