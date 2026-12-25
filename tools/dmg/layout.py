"""How the disk looks when it opens."""
app = defines["app"]
format = "ULFO"
filesystem = "HFS+"
files = [app]
symlinks = {"Applications": "/Applications"}
background = defines["art"]+"/disk.tiff"
icon = app+"/Contents/Resources/Ashen.icns"
window_rect = ((200, 160), (660, 452))                 # the picture and the title bar
default_view = "icon-view"
show_status_bar = show_tab_view = show_toolbar = show_pathbar = show_sidebar = False
icon_size, text_size = 128, 13
icon_locations = {"Ashen.app": (180, 205), "Applications": (480, 205),
                  # Out of sight for whoever has Finder show hidden files.
                  **{name: (180, 900) for name in (".background.tiff", ".VolumeIcon.icns", ".DS_Store", ".fseventsd", ".Trashes")}}
