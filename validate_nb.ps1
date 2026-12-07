Add-Type -AssemblyName System.Web.Extensions
$j = New-Object System.Web.Script.Serialization.JavaScriptSerializer
$obj = $j.Deserialize([System.IO.File]::ReadAllText('C:\Users\Lenovo\Desktop\AUV\gate-detection-colab.ipynb'), [object])
Write-Host "Valid JSON notebook"
Write-Host "Cells: $($obj.Cells.Count)"
foreach ($c in $obj.Cells) {
    $ct = $c["cell_type"]
    $src = $c["source"]
    Write-Host ("  {0}: {1} lines" -f $ct, $src.Count)
}
