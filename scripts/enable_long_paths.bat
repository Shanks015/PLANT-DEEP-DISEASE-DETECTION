@echo off
:: Enable Windows Long Path Support
:: Requires Administrator privileges

echo Checking for Administrator privileges...
net session >nul 2>&1
if %errorLevel% == 0 (
    echo Administrator privileges confirmed.
    echo Enabling LongPathSupport in Registry...
    reg add "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled /t REG_DWORD /d 1 /f
    if %errorLevel% == 0 (
        echo [SUCCESS] Long Path Support enabled.
        echo Please restart your terminal or IDE for changes to take effect.
    ) else (
        echo [ERROR] Failed to update Registry.
    )
) else (
    echo [ERROR] Must be run as Administrator.
    echo Right-click this file and select "Run as administrator".
)
pause
