$ErrorActionPreference = 'Stop'

$courseCommit = '60a4b9bc3c98e2a65d268cf50f38b50b99a4ee67'
$source = "https://raw.githubusercontent.com/omroot/DLinFinance-BaruchMFE2026/$courseCommit/final_project"
$dataDirectory = Join-Path (Split-Path -Parent $PSScriptRoot) 'data'
New-Item -ItemType Directory -Force -Path $dataDirectory | Out-Null

$blobs = [ordered]@{
    'FamaFrench_5_Factors_daily_returns.csv' = '20afd7f6a963be7345b76d6fc6a48443ded028b5'
    'sp500_metadata.csv' = '2d0268d6c60cb049c8f3807205e9e5c357ececa1'
    'sp500_prices_with_metadata.parquet.zip' = 'c164c445392ffbaaf9558515218563c7ad08f427'
}

foreach ($name in $blobs.Keys) {
    $destination = Join-Path $dataDirectory $name
    if (Test-Path -LiteralPath $destination) {
        $actualBlob = git hash-object --no-filters $destination
        if ($LASTEXITCODE -eq 0 -and $actualBlob -eq $blobs[$name]) { continue }
    }

    Write-Output "Downloading $name"
    $temporary = "$destination.download"
    curl.exe --fail --silent --show-error --location --retry 2 "$source/$name" --output $temporary
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $name" }
    $actualBlob = git hash-object --no-filters $temporary
    if ($LASTEXITCODE -ne 0 -or $actualBlob -ne $blobs[$name]) {
        throw "Git blob checksum mismatch for $name"
    }
    Move-Item -LiteralPath $temporary -Destination $destination -Force
}

$archive = Join-Path $dataDirectory 'sp500_prices_with_metadata.parquet.zip'
$prices = Join-Path $dataDirectory 'sp500_prices_with_metadata.parquet'
if (!(Test-Path -LiteralPath $prices)) {
    Expand-Archive -LiteralPath $archive -DestinationPath $dataDirectory
    if (!(Test-Path -LiteralPath $prices)) { throw 'Expected parquet file was missing from the archive' }
}
Write-Output "Course data ready in $dataDirectory"
