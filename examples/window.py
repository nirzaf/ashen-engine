"""Late sun through one west window."""
DURATION = 2

def build(s,t):
    s.light(time=16.4)
    s.camera((1.23-.22*t,-2.85,1.65),(-.55,.15,1.08),38)
    def wall(x,y,z,w,d,h,color="#e3d8bf"):
        s.add("box",color,(x,y,z),(w,d,h),roughness=.8,grain=.16)
    wall(0,0,-.16,5.1,7.1,.16,"#a48163")
    wall(0,0,3.19,5.1,7.1,.16)
    wall(0,3.45,0,5,.1,3.2)
    wall(0,-3.45,0,5,.1,3.2)
    wall(2.45,0,0,.1,7,3.2,"#ab4328")
    for y in (-2.25,2.25): wall(-2.45,y,0,.1,2.5,3.2)
    for z,h in ((0,.72),(2.85,.35)): wall(-2.45,0,z,.1,2,h)
    wall(-2.4,0,.67,.36,2.12,.06)
    wall(-2.45,0,.72,.08,.055,2.13)
    wall(-2.45,0,2.15,.08,2,.055)
    s.add("cylinder","#603624",(-.48,.15,.77),(1.78,1.78,.075),roughness=.4)
    s.add("cylinder","#492b21",(-.48,.15,0),(.34,.34,.77))
    s.add("bottle","#256468",(-.77,.34,.845),1.6,roughness=.24)
    s.add("mug","#faf1d8",(-.24,-.12,.845),1.7,rot=(0,0,28))
    s.add("sphere","#e09438",(-.79,-.18,.965),.12,grain=.3)
