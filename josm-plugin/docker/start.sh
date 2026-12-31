Xvfb :1 -screen 0 1440x900x24 &
export DISPLAY=:1
sleep 1
openbox &
x11vnc -display :1 -forever -shared -nopw -quiet -bg
websockify --web /usr/share/novnc 6080 localhost:5900 &
sleep infinity
