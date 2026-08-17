[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

function Set-Phase2UserSecret {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name
    )

    $secureValue = Read-Host "Paste $Name" -AsSecureString
    $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureValue)
    try {
        $plainValue = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer)
        if ([string]::IsNullOrWhiteSpace($plainValue)) {
            throw "$Name cannot be empty."
        }
        [Environment]::SetEnvironmentVariable($Name, $plainValue, 'User')
    }
    finally {
        if ($pointer -ne [IntPtr]::Zero) {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer)
        }
        Remove-Variable plainValue -ErrorAction SilentlyContinue
    }
}

Set-Phase2UserSecret -Name 'USDA_NASS_API_KEY'
Set-Phase2UserSecret -Name 'NASA_EARTHDATA_TOKEN'

$usdaConfigured = -not [string]::IsNullOrWhiteSpace(
    [Environment]::GetEnvironmentVariable('USDA_NASS_API_KEY', 'User')
)
$earthdataConfigured = -not [string]::IsNullOrWhiteSpace(
    [Environment]::GetEnvironmentVariable('NASA_EARTHDATA_TOKEN', 'User')
)

[pscustomobject]@{
    USDA_NASS_API_KEY_Configured = $usdaConfigured
    NASA_EARTHDATA_TOKEN_Configured = $earthdataConfigured
    CredentialValuesDisplayed = $false
}
