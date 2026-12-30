param(
    [Parameter(Mandatory=$true)][string]$InputDocx,
    [Parameter(Mandatory=$true)][string]$OutputPdf
)

$ErrorActionPreference = 'Stop'
$inputResolved = (Resolve-Path -LiteralPath $InputDocx).Path
$outputResolved = [System.IO.Path]::GetFullPath($OutputPdf)
$taskRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot)).TrimEnd('\') + '\'
if (-not $inputResolved.StartsWith($taskRoot, [System.StringComparison]::OrdinalIgnoreCase) -or
    -not $outputResolved.StartsWith($taskRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Report render paths must stay inside this homework workspace.'
}
[System.IO.Directory]::CreateDirectory((Split-Path -Parent $outputResolved)) | Out-Null
$application = $null
$document = $null
$ownedInstance = $false
try {
    $application = New-Object -ComObject Word.Application
    if ($application.Documents.Count -ne 0) {
        throw 'The COM instance already contains documents; leaving it unchanged.'
    }
    $ownedInstance = $true
    $application.Visible = $false
    $application.DisplayAlerts = 0
    $document = $application.Documents.Open($inputResolved, $false, $true)
    $document.Repaginate()
    $pages = $document.ComputeStatistics(2)
    $document.ExportAsFixedFormat($outputResolved, 17)
    Write-Output "Exported $pages pages to $outputResolved"
} finally {
    $taskInvoke = [System.Reflection.BindingFlags]::InvokeMethod -bor [System.Reflection.BindingFlags]::OptionalParamBinding
    try {
        if ($null -ne $document) {
            $document.GetType().InvokeMember('Close', $taskInvoke, $null, $document, [object[]]@(0)) | Out-Null
        }
    } finally {
        try {
            if ($null -ne $application -and $ownedInstance) {
                $application.GetType().InvokeMember('Quit', $taskInvoke, $null, $application, [object[]]@(0)) | Out-Null
            }
        } finally {
            if ($null -ne $document) {
                [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($document) | Out-Null
            }
            if ($null -ne $application) {
                [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($application) | Out-Null
            }
        }
    }
}
