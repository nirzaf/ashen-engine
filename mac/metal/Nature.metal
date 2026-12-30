// GPU volumes (fire, smoke, steam, dust, fog, falls), water (waves, sectional surf,
// rock parting, wakes, ripples) and weather (rain, snow, lightning, wet glass, snow thickness).
// Shared by Mac Metal and Linux OpenGL; compiled only when ASHEN_NATURE is 1.
#if ASHEN_NATURE

// BEGIN NATURE_COMMON
#if ASHEN_GL
#define WHOLE                  // of Core.metal, which GL does not read
#endif
// The sea is a plain surface. What grows, wears pictures, is a person or a town is compiled without its waves.
#if ASHEN_GL || !(ASHEN_MATTER || ASHEN_GROW || ASHEN_FOLK || ASHEN_CITY || ASHEN_PAINT || ASHEN_WORN)
#define NAT_SEA 1
#else
#define NAT_SEA 0
#endif
inline int natBase(constant CoreView &view) {
    return 3*int(view.sky.x+.5f)+2*int(view.sky.y+.5f)+int(view.adaptation.x+.5f);
}

inline float4 natRow(constant CoreView &view, int k) {
    return skyRow(view, natBase(view)+k);
}

// Spatially uncorrelated per-pixel hash stratified across exposure samples: kills IGN moiré/wood-grain contours and dot grain.
inline float natNoise(float2 pixel, float turn, float nSub) {
    float h = studioHash(float3(floor(pixel), 13.71f));
    return fract(h+(turn+.5f)/max(1.f, nSub));
}

inline float natZig(float x, float seed) {
    float i = floor(x);
    return mix(studioHash(float3(i, seed, 1.7f))-.5f, studioHash(float3(i+1.f, seed, 1.7f))-.5f, x-i);
}

inline float natBathyAt(float2 xy, constant CoreView &view, int bStart, float4 bBox) {
    float2 g = clamp((xy-bBox.xy)/2.75f, 0.f, 31.f);
    int2 c = min(int2(floor(g)), int2(30));
    float2 f = g-float2(c);
    int i00 = c.y*32+c.x, i10 = i00+1, i01 = i00+32, i11 = i01+1;
    float d00 = natRow(view, bStart+(i00>>2))[i00&3];
    float d10 = natRow(view, bStart+(i10>>2))[i10&3];
    float d01 = natRow(view, bStart+(i01>>2))[i01&3];
    float d11 = natRow(view, bStart+(i11>>2))[i11&3];
    return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
}

// Lists that never change stand out here. On the stack of a function each is an address, and Apple's compiler stops where
// a large shader walks one: "Unable to materialize frameindex".
#if ASHEN_GL
#define FIXED const
#else
#define FIXED constant /* where Metal keeps them */
#endif
FIXED float2 natWaveWay[6] = {float2(-.38f,.925f), float2(.26f,.966f), float2(-.16f,.987f), float2(.48f,.877f), float2(-.62f,.785f), float2(.11f,.994f)};
FIXED float natWaveLong[6] = {34.f, 21.f, 13.5f, 8.2f, 4.9f, 2.8f};
FIXED float natWaveTall[6] = {.34f, .25f, .17f, .11f, .08f, .05f};
FIXED float natSheetAt[3] = {.18f, .50f, .82f};
FIXED float natSheetSide[3] = {1.f, 0.f, -1.f};
FIXED float natRainCell[4] = {.36f, .86f, 2.05f, 4.90f};
FIXED float natRainNear[4] = {.40f, 2.4f, 7.6f, 20.5f};
FIXED float natRainFar[4] = {3.2f, 9.6f, 25.0f, 62.0f};
FIXED float natDropSize[3] = {18.f, 34.f, 56.f};

// Local water depth (positive underwater, negative on land/rocks) and its horizontal gradient.
WHOLE inline float natDepth(float2 xy, constant CoreView &view, thread float2 &gradD) {
    float4 hdr = natRow(view, 0);
    gradD = float2(0.f);
    if ((int(hdr.w+.5f)&1)==0) return 30.f;
    float4 bBox = natRow(view, 3);
    int bStart = 8+int(hdr.y+.5f)+4*int(hdr.z+.5f);
    // Fade the measured bed and its slope separately. Differencing the fade would invent a reef.
    float fade = smoothstep(30.f, 39.f, length(xy-view.eyeAndPlane.xy));
    float sea = 25.f;
    float2 slope = float2(0.f);
    if (fade>0.f && bBox.w>0.f) {
        float a = xy.x*.045f, b = xy.x*.11f+1.3f;
        float shore = xy.y-bBox.z-1.8f*sin(a)-.9f*sin(b);
        float grade = bBox.w*(shore<0.f ? .82f : 1.f);
        sea = shore*grade;
        slope = float2(-.081f*cos(a)-.099f*cos(b),1.f)*grade;
    }
    if (fade>=1.f) { gradD = slope; return sea; }
    float d = natBathyAt(xy, view, bStart, bBox);
    float eps = 1.375f;
    float dx = natBathyAt(xy+float2(eps, 0.f), view, bStart, bBox)-natBathyAt(xy-float2(eps, 0.f), view, bStart, bBox);
    float dy = natBathyAt(xy+float2(0.f, eps), view, bStart, bBox)-natBathyAt(xy-float2(0.f, eps), view, bStart, bBox);
    gradD = mix(float2(dx, dy)/(2.f*eps), slope, fade);
    return mix(d, sea, fade);
}

// Exact falling-water sheet centerline XY and ledge kinematics at height z (branchless, zero inner loop).
WHOLE inline float2 natFallsKinematics(float z, float4 v0, float4 v1, float2 wind, float4 lRow, float dropK, float2 fwd2,
                                 thread float &ledgePush, thread float &ledgeAerate, thread float &ledgeSplit) {
    float H = max(v1.w, .05f);
    float fall = max(v0.z-z, 0.f);
    float ucF = clamp(fall/H, 0.f, 1.05f);
    float tFall = sqrt(fall*.204f);
    float lStep = lRow.w;
    ledgePush = 0.f; ledgeAerate = 0.f; ledgeSplit = 0.f;
    if (lRow.x>.08f && lRow.x<.92f) {
        float a0 = smoothstep(lRow.x-.03f, lRow.x+.11f, ucF), h0 = exp(-pow((ucF-lRow.x)/.065f, 2.f));
        ledgePush += a0*lStep*.70f; ledgeAerate = max(ledgeAerate, h0*.82f+a0*.24f); ledgeSplit += a0*.42f;
    }
    if (lRow.y>.08f && lRow.y<.92f) {
        float a1 = smoothstep(lRow.y-.03f, lRow.y+.11f, ucF), h1 = exp(-pow((ucF-lRow.y)/.065f, 2.f));
        ledgePush += a1*lStep*.45f; ledgeAerate = max(ledgeAerate, h1*.82f+a1*.24f); ledgeSplit += a1*.60f;
    }
    if (lRow.z>.08f && lRow.z<.92f) {
        float a2 = smoothstep(lRow.z-.03f, lRow.z+.11f, ucF), h2 = exp(-pow((ucF-lRow.z)/.065f, 2.f));
        ledgePush += a2*lStep*.45f; ledgeAerate = max(ledgeAerate, h2*.82f+a2*.24f); ledgeSplit += a2*.78f;
    }
    float fLen = length(v1.xy);
    float launch = fLen*tFall*(.78f+.22f*dropK)+ledgePush;
    float2 drift = wind*(pow(ucF, 1.9f)*tFall*(.16f+.32f*dropK));
    return v0.xy+fwd2*launch+drift;
}

// Keep the original 1080-line geometry at every size. Pixel filtering belongs to the surface normals.
inline float natWaveFoot(float dist) { return max(.08f, dist/675.f); }

// Continuous GPU water surface: 6 directional Gerstner swells, bathymetry shoaling and sectional
// breaking, rock wave-parting with leeward V-shadow, Kelvin wakes, dispersive ripples, shore wash and plunge pools.
WHOLE inline float3 natWaterDisplaceEx(float3 p0, float t, float foot, constant CoreView &view, bool needFoam,
                                 thread float3 &outNormal, thread float &outFoam, thread float &outCrest, thread float &outDepth) {
    float4 hdr = natRow(view, 0), w0 = natRow(view, 1), w1 = natRow(view, 2);
    float hs = hdr.x, chop = w0.x, z0 = w0.y, grav = max(w0.z, .2f), foamScale = w0.w;
    float2 flow = w1.xy; float chanHW = w1.z, clarity = w1.w;
    bool hasChan = chanHW>0.f;
    int nWakes = min(int(hdr.y+.5f), 8);
    float fl = length(flow);
    float2 ahead = fl>1e-4f ? flow/fl : float2(0.f, -1.f);
    float2 right = float2(-ahead.y, ahead.x);
    float lscale = max(.45f, sqrt(max(.25f, hs)));

    float2 gradD = float2(0.f);
    float depth = hasChan ? 2.2f : natDepth(p0.xy, view, gradD);
    outDepth = max(0.f, depth);
    float gLen = length(gradD);
    bool nearBed = !hasChan && ((int(hdr.w+.5f)&1)!=0) && depth<max(4.8f*hs, 2.4f);
    float2 shoreDir = gLen>1e-4f ? -gradD/gLen : ahead; // upslope toward shallow ground or bank
    float2 alongShore = float2(-shoreDir.y, shoreDir.x);

    // Rock wave-parting: accumulate crest deflection, phase bend, leeward wave shadow, bow surge and safe clearance.
    // Scale spray/wake foam by real hydrodynamic energy so boulders in a calm lake never trail hard white streaks.
    float rockEnergy = hasChan ? saturate(fl*.45f) : smoothstep(.28f, .95f, hs);
    float rockShadow = 1.f, rockClear = 1.f, rockPhase = 0.f, rockFoam = 0.f;
    float2 rockDeflect = float2(0.f);
    float3 disp = float3(0.f);
    float2 grad = float2(0.f);
    for (int i=0; i<nWakes; ++i) {
        float4 wk = natRow(view, 8+i);
        if (wk.z==0.f && wk.w==0.f) break;
        if (wk.z<=0.f || wk.w<=0.f) continue;
        float2 rel = p0.xy-wk.xy;
        float r = length(rel), R = wk.z, dr = r-R;
        rockClear = min(rockClear, smoothstep(-.05f, .65f, dr));
        if (rockEnergy>.01f && dr>-.4f && dr<7.f*R+5.f*hs+2.f) {
            float2 rdir = r>1e-3f ? rel/r : float2(0.f, 1.f);
            float down = dot(rel, ahead), lat = dot(rel, right), alat = abs(lat);
            // Incoming crest parts smoothly around left and right flanks of the rock.
            float wrap = exp(-pow(max(dr, 0.f)/max(1.8f*R+1.2f*hs, .55f), 2.f))*rockEnergy;
            float flank = smoothstep(-.4f*R, .6f*R, down+R);
            rockPhase += wrap*1.15f*(1.f-.45f*saturate(abs(dot(rdir, right))));
            float sLat = clamp(lat/max(.55f*R, .25f), -1.f, 1.f);
            rockDeflect += right*(sLat*wrap*.55f*exp(-pow((down+.25f*R)/max(1.6f*R, .5f), 2.f)));
            // Sheltered V-wake in the lee of the rock where primary swell parts and drops.
            if (down>-.15f*R) {
                float leeW = R*(.92f+.22f*max(down, 0.f)/max(R, .3f));
                float inLee = exp(-pow(alat/max(leeW, .25f), 2.f))*exp(-max(down, 0.f)/max(4.8f*R+2.5f*hs, 1.5f))*smoothstep(-.15f*R, .35f*R, down);
                rockShadow *= (1.f-.72f*inLee*min(wk.w, 1.f)*rockEnergy);
                // Twin parted shear arms of aerated whitewater trailing past the rock shoulders.
                float c1 = coreGrain(float3(p0.xy*2.4f-ahead*1.1f*t, .55f*t));
                float arm = exp(-pow((alat-.88f*leeW)/max(.24f*R+.07f*max(down, 0.f), .16f), 2.f))*exp(-max(down, 0.f)/max(4.6f*R+2.f*hs, 1.5f))*smoothstep(-.05f*R, .35f*R, down);
                rockFoam = max(rockFoam, smoothstep(.24f, .68f, arm*(.45f+.95f*c1)*wk.w)*rockEnergy);
                grad += right*(sLat*arm*.18f*sin(4.8f*alat/max(R, .3f)-4.2f*t)*rockEnergy);
            }
            // Windward bow impact surge and cellular spray collar on the up-wave rock face.
            float upFace = saturate(.58f-.42f*dot(rdir, ahead));
            float c2 = coreGrain(float3(p0.xy*3.4f-ahead*1.3f*t+5.f, .75f*t));
            float collar = exp(-max(dr, 0.f)/max((.22f+.42f*hs)*(.45f+.85f*upFace), .12f))*wk.w*(.45f+.80f*upFace)*rockEnergy;
            float surge = exp(-max(dr, 0.f)/(.50f+.55f*hs))*wk.w*upFace*rockEnergy;
            disp.z += surge*(.05f+.16f*hs)*(.6f+.4f*sin(2.5f*t-2.1f*max(dr, 0.f)))*flank*smoothstep(-.25f, .05f, dr);
            grad += rdir*(-surge*(.12f+.20f*hs));
            rockFoam = max(rockFoam, smoothstep(.32f, .74f, collar*(.48f+.85f*c2))*smoothstep(-.22f, .04f, dr));
        }
    }

    // Bathymetry shoaling, sectional plunging/spilling wave-group breaking, and smooth swash run-up on wet sand.
    float shoal = 1.f, curl = 0.f, bankFoam = 0.f, shoreTap = 1.f;
    if (hasChan) {
        float edge = abs(p0.y)/chanHW;
        shoal = 1.f-.45f*smoothstep(.65f, 1.f, edge);
        outDepth = 2.2f*(1.f-.82f*edge*edge);
        bankFoam = .48f*smoothstep(.88f, .995f, edge);
    } else if (nearBed) {
        shoreTap = smoothstep(-.03f, .30f, depth);
        float dEff = max(depth, .14f);
        shoal = depth>0.f ? clamp(pow(2.20f*hs/dEff, .38f), 1.f, 2.35f)*smoothstep(0.f, .24f, depth) : 0.f;
        // Crossing along-shore wave groups break the surf into peeling 8..22 m sections instead of one straight line.
        float sAlong = dot(p0.xy, alongShore);
        float section = .54f+.28f*sin(sAlong*.21f+.48f*t+.8f*sin(sAlong*.07f))+.18f*cos(sAlong*.11f-.33f*t+1.4f);
        float hLoc = hs*max(shoal, .85f)*(.72f+.56f*section);
        // Break where ground depth drops near the Miche depth limit (~0.95 * H_local), further parted by rockShadow.
        curl = smoothstep(.06f, .30f, depth)*exp(-pow((depth-.95f*hLoc)/max(.44f*hs, .20f), 2.f))*smoothstep(.36f, .78f, section)*rockShadow;
        // Swash run-up surging smoothly up and receding down the wet beach, synced with deposits() shore foam.
        float swashK = smoothstep(.16f, .46f, hs);
        if (swashK>.01f && depth<.45f && depth>-.22f) {
            float ph = t*2.4f+coreGrain(float3(p0.xy*1.1f, 1.f))*1.8f+.35f*sin(t*3.9f+sAlong*.25f);
            float surgeUp = .5f+.5f*sin(ph);
            float runup = (.018f+.055f*surgeUp)*swashK;
            disp.z += runup*(1.f-shoreTap)*smoothstep(-.22f, .06f, depth);
            float laceN = coreGrain(float3(p0.xy*3.8f, .55f*t))*.65f+coreGrain(float3(p0.xy*8.8f+7.f, .85f*t))*.35f;
            float rim = exp(-pow((depth-.05f+.08f*surgeUp)/.11f, 2.f))*smoothstep(.30f, .74f, laceN)*swashK;
            bankFoam = max(bankFoam, saturate(rim*.96f*smoothstep(-.14f, .02f, depth)));
        }
    }

    float jacobian = 0.f;
    // Keep wave vector kd spatially constant inside dot(kd, p0.xy) so rock/shore refraction never folds triangles into black shards.
    for (int i=0; i<6; ++i) {
        float2 kd = natWaveWay[i].x*right+natWaveWay[i].y*ahead;
        float k = 6.2831853f/(natWaveLong[i]*lscale);
        float filt = 1.f/(1.f+1.9f*(k*foot)*(k*foot));
        float amp = .52f*hs*natWaveTall[i]*shoal*filt*mix(rockShadow, 1.f, .25f*float(i)/5.f);
        float om = sqrt(grav*k);
        float shallowLag = nearBed ? .95f*log(1.f+max(0.f, 2.4f*hs-outDepth))*smoothstep(-.05f, .35f, depth) : 0.f;
        float ph = k*dot(kd, p0.xy)-om*t+float(i)*1.71f-shallowLag-rockPhase;
        float sn = sin(ph), cs = cos(ph);
        float q = min(.72f, chop*(.38f+.26f*curl)/max(k*amp*5.8f, .20f))*rockClear;
        disp.xy -= kd*(q*amp*sn)*shoreTap;
        disp.z += amp*cs;
        grad -= kd*(amp*k*sn);
        jacobian += q*amp*k*cs;
    }
    // Coherent shoaling shore-breaker train aligned smoothly to beach bathymetry: rises, steepens, curls forward and peels.
    if (nearBed && !hasChan && hs>.20f && gLen>.02f) {
        float shoreDist = clamp(max(depth, 0.f)/max(gLen, .07f), 0.f, 36.f);
        float sAlong = dot(p0.xy, alongShore);
        float peel = .55f+.28f*sin(sAlong*.18f+.42f*t)+.17f*cos(sAlong*.31f-.29f*t+1.2f);
        float kB = 6.2831853f/max(7.5f, 11.5f*hs);
        float omB = sqrt(grav*kB)*.86f;
        float bendB = .45f*sin(sAlong*.11f+.7f)+.25f*cos(sAlong*.23f);
        float phB = kB*shoreDist+omB*t+bendB-rockPhase*.55f;
        float csB = cos(phB), snB = sin(phB);
        float zone = smoothstep(.10f, .48f, depth)*exp(-pow((depth-1.15f*hs)/max(.85f*hs, .48f), 2.f))*rockShadow*rockClear;
        float rise = zone*hs*(.92f+.45f*peel);
        // Steep asymmetric shoreward wall + curling forward-pitched lip right over the trough!
        float crestW = pow(max(0.f, csB), 1.35f);
        float lipCurl = pow(max(0.f, csB), 2.15f);
        disp.z += rise*(.85f*csB+.48f*lipCurl)-zone*hs*.28f*max(0.f, -csB);
        disp.xy += shoreDir*(rise*(1.25f*lipCurl+.38f*crestW)*shoreTap);
        grad += shoreDir*(rise*kB*(.95f*snB+1.55f*crestW*smoothstep(-.25f, .75f, snB)));
        jacobian += rise*kB*(.60f*crestW+.95f*lipCurl);
        curl = max(curl, zone*(.62f+.72f*lipCurl)*smoothstep(.12f, .72f, csB));
    }
    if (hasChan) {
        float2 rq = p0.xy*.95f-flow*(.8f*t);
        float rf = (coreGrain(float3(rq, .35f*t))-.5f)*(hs*.75f)/(1.f+2.5f*foot*foot);
        disp.z += rf;
        grad += float2(coreGrain(float3(rq+float2(.2f,0.f), .35f*t))-coreGrain(float3(rq-float2(.2f,0.f), .35f*t)),
                       coreGrain(float3(rq+float2(0.f,.2f), .35f*t))-coreGrain(float3(rq-float2(0.f,.2f), .35f*t)))*(1.8f*hs/(1.f+3.f*foot*foot));
    }

    // Boat Kelvin V-wakes and dispersive capillary-gravity ripples.
    float wakeFoam = rockFoam;
    for (int i=0; i<nWakes; ++i) {
        float4 wk = natRow(view, 8+i);
        if (wk.z==0.f && wk.w==0.f) break;
        if (wk.z>0.f && wk.w>0.f) continue;
        float2 rel = p0.xy-wk.xy;
        if (wk.w<0.f) {
            float spd = -wk.w;
            float2 hdir = float2(cos(wk.z), sin(wk.z)), hside = float2(-hdir.y, hdir.x);
            float behind = -dot(rel-hdir*1.45f, hdir), across = dot(rel, hside);
            if (behind>0.f && behind<90.f) {
                float u = behind+.25f, ratio = abs(across)/(u+.45f);
                if (ratio<.50f) {
                    float cusp = exp(-pow((ratio-.34f)/.078f, 2.f))*smoothstep(0.f, 1.5f, behind);
                    float decay = exp(-u*.024f)/(1.f+3.f*foot*foot);
                    float kw = clamp(9.81f/max(spd*spd, 1.6f), 1.3f, 5.2f);
                    float phW = kw*(1.45f*u-2.6f*abs(across))-3.6f*t;
                    float feather = sin(phW), transW = cos(kw*1.15f*u-2.f*t)*exp(-ratio*ratio*12.f);
                    float ampW = min(.22f, .026f*spd)*decay;
                    disp.z += ampW*(cusp*feather+.42f*transW);
                    float sA = across>=0.f ? 1.f : -1.f;
                    grad += (hside*(sA*-2.6f*kw*cusp)+hdir*(-1.45f*kw*cusp))*(ampW*.85f*cos(phW));
                    float sternU = behind-2.4f;
                    float propWash = sternU>-.3f ? exp(-pow(across/(.34f+.042f*max(sternU,0.f)),2.f))*exp(-max(sternU,0.f)*.05f)*smoothstep(-.3f,.6f,sternU) : 0.f;
                    wakeFoam = max(wakeFoam, saturate(propWash*.92f+cusp*exp(-u*.042f)*.62f*smoothstep(.15f,.85f,feather)));
                }
            }
        } else {
            float r = length(rel);
            float tau = wk.z<-1e8f ? (t+fract(wk.x*.17f+wk.y*.31f)*2.8f - 2.8f*floor((t+fract(wk.x*.17f+wk.y*.31f)*2.8f)/2.8f)) : (t+wk.z);
            if (tau>0.f && r<22.f) {
                float front = 1.35f*tau;
                float env = exp(-pow((r-front*.82f)/(.34f+.22f*tau),2.f))*smoothstep(front+.25f,front-.12f,r)*exp(-tau*.36f)/(1.f+.45f*r+10.f*foot*foot);
                float kr = 24.f/(1.f+.18f*tau), ph = kr*(r-front)-5.5f*tau;
                disp.z += .016f*wk.w*env*sin(ph);
                if (r>1e-3f) grad += (rel/r)*(.016f*wk.w*env*kr*cos(ph));
            }
        }
    }

    // Waterfall plunge pool: pure function of time and incoming water flux (upwelling whitewater at foot
    // and outward-drifting thinning foam rafts).
    // Select nearest active falling volume in a tiny branchless scan so Metal never unrolls heavy pool math.
    float plungeFoam = 0.f;
    int nVolsP = min(int(hdr.z+.5f), 16);
    if (nVolsP>0) {
        int vStartP = 8+int(hdr.y+.5f);
        int bestVi = -1;
        float bestD2 = 1e9f;
        for (int vi=0; vi<nVolsP; ++vi) {
            float4 fv3 = natRow(view, vStartP+4*vi+3);
            if (fv3.w<65536.f) continue;
            float4 fv0 = natRow(view, vStartP+4*vi), fv1 = natRow(view, vStartP+4*vi+1);
            float H = max(fv1.w, .05f);
            if (fv0.z<=z0+.25f || fv0.z-H>z0+1.8f) continue;
            float2 d0 = p0.xy-fv0.xy;
            float d2 = dot(d0, d0);
            if (d2<bestD2) { bestD2 = d2; bestVi = vi; }
        }
        if (bestVi>=0 && bestD2<1600.f) {
            int hdrFlagsP = int(hdr.w+.5f);
            bool hasLedgesP = (hdrFlagsP&2)!=0;
            int ledgeBaseP = vStartP+4*nVolsP+((hdrFlagsP&1)!=0 ? 256 : 0);
            float2 windP = view.climate.xy;
            float poolMask = rockClear;
            float4 fv0 = natRow(view, vStartP+4*bestVi), fv1 = natRow(view, vStartP+4*bestVi+1);
            float4 fv2 = natRow(view, vStartP+4*bestVi+2), fv3 = natRow(view, vStartP+4*bestVi+3);
            float bitsP = floor(fv3.w+5e-4f);
            float tmp2P = floor(bitsP/1024.f);
            float lipRP = 1.f+15.f*((tmp2P-64.f*floor(tmp2P/64.f))/63.f);
            float dropKP = floor(tmp2P/64.f)/63.f;
            float4 lRowP = hasLedgesP ? natRow(view, ledgeBaseP+bestVi) : float4(0.f);
            float fLenP = length(fv1.xy);
            float2 fwdF = fLenP>1e-3f ? fv1.xy/fLenP : float2(0.f, -1.f);
            float2 latF = float2(-fwdF.y, fwdF.x);
            float lPp, lAp, lSp;
            float2 cHit = natFallsKinematics(z0, fv0, fv1, windP, lRowP, dropKP, fwdF, lPp, lAp, lSp);
            float fallP = max(fv0.z-z0, .1f);
            float vLipP = max(abs(fv1.z), 3.6f);
            float vHit = sqrt(vLipP*vLipP+19.62f*fallP);
            float flux = saturate(fv2.x*fv0.w*(1.f+.22f*lipRP)*(vHit*.10f)*.54f);
            float wHit = fv0.w*lipRP*(1.f+.18f*lSp)+fv2.z*pow(fallP, .82f)*.38f;
            float tHit = fv0.w*(.48f/sqrt(4.2f)+.32f+.24f*lAp)+fv2.z*pow(fallP, .78f)*(.18f+.24f*dropKP);
            float wSeg = max(wHit*.78f, .25f);
            float2 relP = p0.xy-cHit;
            float latP = dot(relP, latF), fwdP = dot(relP, fwdF);
            float dLat = latP-clamp(latP, -wSeg, wSeg);
            float2 dOut = latF*dLat+fwdF*fwdP;
            float distP = length(dOut);
            float ringReach = 12.f+15.f*flux+wSeg;
            if (flux>=.01f && distP<=ringReach) {
                float2 outDir = distP>1e-4f ? dOut/distP : fwdF;
                float seedP = floor(fv2.w+5e-4f);

                // 1. Upwelling heave and aerated whitewater right where the falling curtain enters the pool.
                // Keep heave and surface tilt gentle so grazing planar reflections never poke above the far cliff into sky.
                float boilRad = max(tHit*1.10f+.55f, .55f);
                float rBoil = distP/boilRad;
                float boilEnv = exp(-rBoil*rBoil*1.25f)*poolMask;
                if (boilEnv>.005f) {
                    float2 qB = p0.xy*1.85f-outDir*(2.0f*t)+seedP*3.7f;
                    float b1 = coreGrain(float3(qB, 1.75f*t));
                    disp.z += (.005f+.009f*flux)*boilEnv*(.40f+.75f*b1);
                    if (needFoam) {
                        plungeFoam = max(plungeFoam, saturate(flux*boilEnv*(.62f+.52f*b1)));
                    }
                }

                // 2. Outward-drifting foam plumes that thin organically into wispy rafts (no hard round outer edge).
                if (needFoam) {
                    float foamReach = (2.1f+2.6f*flux)*(1.f+.10f*wSeg);
                    float rNorm = distP/max(foamReach, .8f);
                    if (rNorm<1.65f && poolMask>.005f) {
                        float driftSpd = (1.10f+.45f*flux)*(.58f+.54f*exp(-rNorm*1.4f));
                        float2 flowUV = p0.xy-outDir*(driftSpd*t);
                        float n1 = coreGrain(float3(flowUV*.95f, .28f*t+seedP*3.1f));
                        float2 fP2 = float2(flowUV.x*.8f-flowUV.y*.6f, flowUV.x*.6f+flowUV.y*.8f)+(n1-.5f)*1.25f;
                        float n2 = coreGrain(float3(fP2*2.25f+5.3f, .44f*t+seedP*7.3f));
                        float rEff = max(0.f, rNorm+.48f*(n1-.5f)+.24f*(n2-.5f));
                        float fwdBias = .65f+.35f*saturate(fwdP/max(distP+.35f, .35f));
                        float rockFeather = smoothstep(0.f, .85f, poolMask+.35f*(n1-.5f));
                        float envF = exp(-rEff*1.95f)*smoothstep(1.55f, .25f, rEff)*fwdBias*rockFeather;
                        float swirl = .55f*n1+.45f*n2;
                        float driftFoam = flux*envF*smoothstep(.18f+.34f*rEff, .88f, swirl+.24f*exp(-rEff*2.4f));
                        plungeFoam = max(plungeFoam, saturate(driftFoam));
                    }
                }
            }
        }
    }

    if (nearBed && depth<.28f) disp.z *= smoothstep(-.02f, .28f, depth);
    else if (nearBed && depth<.55f) disp.z = max(disp.z, -.24f*max(depth, 0.f));
    if (rockClear<.99f) disp.z = max(disp.z, -.18f*hs*rockClear);
    outCrest = (hs>.22f && clarity>.01f) ? clarity*saturate((disp.z-.08f*min(hs,1.f))/max(.36f*hs,.15f)*.70f+.30f*max(jacobian,0.f)+.38f*curl) : 0.f;
    float whitecap = 0.f;
    if (hs>.28f && foamScale>.01f) {
        float2 wuv = float2(dot(p0.xy, right)*.75f, dot(p0.xy, ahead)*.16f-.42f*t);
        wuv += (float2(coreGrain(float3(p0.xy*.28f, .1f*t)), coreGrain(float3(p0.xy*.28f+19.f, .1f*t)))-.5f)*1.9f;
        float spume = smoothstep(.62f, .88f, .6f*coreGrain(float3(wuv*2.8f,.2f*t))+.4f*coreGrain(float3(wuv*6.5f+5.f,.35f*t)))*smoothstep(.55f,1.7f,hs)*.48f;
        float crestBreak = (disp.z/max(hs,.2f))*(.75f+.55f*coreGrain(float3(p0.xy*.45f-ahead*.5f*t,.25f*t)));
        whitecap = max(smoothstep(.24f, .66f, jacobian*(.85f+.55f*chop)+.42f*crestBreak), spume*saturate(.35f+.65f*disp.z/hs));
    }
    float lipCascade = .65f+.55f*coreGrain(float3(p0.x*1.9f, p0.y*.7f+1.8f*t, .4f*t));
    float breakerFoam = curl*smoothstep(.08f, .44f, (disp.z/max(hs,.1f))*lipCascade+.26f*jacobian+.22f);
    outFoam = saturate(max(foamScale*max(max(whitecap, breakerFoam), max(wakeFoam, bankFoam)), plungeFoam));
    // Keep normal strictly upward-hemisphere so displaced water never flips into black shards at rock/shore seams.
    float gMax = length(grad);
    if (gMax>2.6f) grad *= (2.6f/gMax);
    outNormal = normalize(float3(-grad.x, -grad.y, 1.f));
    return p0+disp;
}

WHOLE inline float3 natWaterDisplace(float3 p0, float t, float foot, constant CoreView &view,
                               thread float3 &outNormal, thread float &outFoam, thread float &outCrest, thread float &outDepth) {
    return natWaterDisplaceEx(p0, t, foot, view, true, outNormal, outFoam, outCrest, outDepth);
}

inline float natSnowLift(float3 at, float3 n, constant CoreView &view) {
    float snow = view.climate.w;
    if (snow<=.01f || n.z<.04f) return 0.f;
    float drift = .65f*coreGrain(at*1.15f+float3(3.7f,1.9f,0.f))+.35f*coreGrain(at*3.4f+9.1f);
    // Keep fire clearings flat and un-drifted.
    float4 hdr = natRow(view, 0);
    int vStart = 8+int(hdr.y+.5f), nVols = min(int(hdr.z+.5f), 16);
    float keep = 1.f;
    for (int vi=0; vi<nVols; ++vi) {
        float4 v0 = natRow(view, vStart+4*vi), v2 = natRow(view, vStart+4*vi+2);
        if (v2.y>.05f) {
            float rM = v0.w*(2.4f+1.35f*v2.y);
            keep *= smoothstep(rM*.6f, rM*1.15f, length(at-v0.xyz));
        }
    }
    // Subtle 3D snow thickness on terrain, ledges and branches (elevated roofs also get subdivided sagging caps).
    return (.034f+.036f*drift)*min(snow, 1.45f)*smoothstep(.08f, .52f, n.z)*keep;
}

WHOLE inline bool natUnderWater(constant CoreView &view) {
    float halfWidth = natRow(view, 2).z;
    return view.viewportAndFlags.w>=0.f && natRow(view, 0).x>0.f && view.eyeAndPlane.z<natRow(view, 1).y-.005f
        && (halfWidth<=0.f || abs(view.eyeAndPlane.y)<=halfWidth);
}

// END NATURE_COMMON

// BEGIN NATURE_SKY
inline float3 natLightningBolt(float3 ray, float3 bDir, float seed, float flash) {
    if (ray.z<-.02f) return float3(0.f);
    float fwd = dot(ray, bDir);
    if (fwd<.42f) return float3(0.f);
    float3 rightB = normalize(cross(bDir, float3(0.f, 0.f, 1.f)));
    float u = dot(ray, rightB)/max(fwd, .2f), h = ray.z, top = bDir.z+.07f;
    if (h>top+.05f) return float3(0.f);
    float y = saturate((top-h)/max(top+.01f, .08f));
    float jag = .046f*natZig(y*6.5f,seed)+.022f*natZig(y*17.f,seed+5.3f)+.010f*natZig(y*43.f,seed+11.7f)+.0045f*natZig(y*97.f,seed+23.1f);
    float uMain = jag*smoothstep(0.f, .08f, y), d0 = abs(u-uMain);
    float core = exp(-d0*d0/1.5e-6f)+.30f*exp(-d0/.0045f);
    for (int b=0; b<3; ++b) {
        float ySplit = b==0 ? .18f : (b==1 ? .41f : .62f), yEnd = min(.96f, ySplit+.44f);
        if (y>ySplit && y<yEnd) {
            float by = (y-ySplit)/(yEnd-ySplit);
            float sgn = (studioHash(float3(seed, float(b), 9.1f))>.5f ? 1.f : -1.f)*(b==1 ? -1.f : 1.f);
            float uSplit = (.046f*natZig(ySplit*6.5f,seed)+.022f*natZig(ySplit*17.f,seed+5.3f)+.010f*natZig(ySplit*43.f,seed+11.7f))*smoothstep(0.f,.08f,ySplit);
            float bJag = .024f*natZig(by*13.f,seed+17.f*float(b+1))+.010f*natZig(by*34.f,seed+29.f*float(b+1));
            float db = abs(u-(uSplit+sgn*(.022f+.062f*by)*pow(by,.88f)+bJag*smoothstep(0.f,.2f,by)));
            core += (1.f-.78f*by)*(.58f*exp(-db*db/1.0e-6f)+.18f*exp(-db/.0034f));
        }
    }
    float vert = smoothstep(top+.035f, top-.025f, h)*smoothstep(-.015f, .018f, h);
    return flash*(float3(1.65f,1.75f,2.05f)*core*vert+float3(.34f,.48f,.92f)*(.12f*exp(-d0/.032f)*vert));
}

WHOLE inline void natureSky(float3 ray, constant CoreView &view, thread float3 &sky, thread bool &under) {
    under = false;
    float4 w0 = natRow(view, 1);
    // Submerged camera looking horizontally/downward sees deep Beer-Lambert ocean scatter, never dry sky.
    if (natUnderWater(view)) {
        float depth = w0.y-view.eyeAndPlane.z;
        float3 sunTint = view.sunlightAndAmbient.xyz*min(1.5f, view.directionAndPower.w*.42f)+view.sunlightAndAmbient.w*.55f;
        float3 deepCol = float3(.009f,.062f,.098f)*sunTint*exp(-float3(.32f,.085f,.052f)*min(depth,18.f))*(.35f+.65f*saturate(ray.z+.55f));
        sky = pow(max(deepCol, float3(0.f)), float3(1.f/2.2f));
        under = true;
        return;
    }
    float4 bolt = natRow(view, 7);
    if (bolt.w>.01f) {
        float3 bDir = normalize(float3(bolt.x, 1.f, bolt.y));
        float bCos = saturate(dot(ray, bDir));
        float cloudGlow = .10f+.44f*pow(bCos, 4.5f)+.85f*pow(bCos, 16.f)*view.weather.x;
        sky += float3(.24f,.33f,.58f)*(bolt.w*cloudGlow*smoothstep(-.04f,.32f,ray.z));
        if (view.viewportAndFlags.w>=0.f) sky += natLightningBolt(ray, bDir, bolt.z, bolt.w);
    }
}
// END NATURE_SKY

// BEGIN NATURE_VERT
#if !ASHEN_GL
WHOLE inline float3 natureVertex(const device CoreObject &o, uint i, float3 at, thread float3 &normal, constant CoreView &view, float time) {
    float4 hdr = natRow(view, 0);
#if !ASHEN_MATTER && !ASHEN_GROW
    if (hdr.x>0.f && o.finish.w==3.f) {
        float vFoot = natWaveFoot(length(view.eyeAndPlane.xyz-at));
        float fFoam, fCrest, fDep;
        return natWaterDisplaceEx(at, time, vFoot, view, false, normal, fFoam, fCrest, fDep);
    }
#endif
    // Give roofs, rocks, edges and solid branches real 3D snow pillow thickness when snow settles;
    // skip alpha-cutout leaf/needle cards (under 0.25 in a plant) so they never detach from stems.
#if ASHEN_GROW
    bool solid = coreFinish(o,i).z>=.25f;
#else
    bool solid = o.finish.z>=0.f;
#endif
    bool eligible = solid && o.wrapped!=~0u && (coreOptics(o.albedo.w).x<.05f) && o.finish.w<2.5f;
    if (eligible && view.climate.w>.01f) {
        float lift = natSnowLift(at, normal, view);
#if ASHEN_GROW
        lift *= .2f;                       // a twig holds about a centimetre
#endif
        // Soft rounded snow blanket that thickens upward and bulges/sags slightly over roof eaves and bevels.
        float eaveBand = smoothstep(.06f, .35f, normal.z)*(1.f-smoothstep(.58f, .92f, normal.z));
        float3 push = normalize(float3(0.f, 0.f, 1.f)+.32f*normal)*lift;
        push.xy += normal.xy*(.55f*lift*eaveBand);
        push.z -= .22f*lift*eaveBand;
        at += push;
    }
    return at;
}
#endif
// END NATURE_VERT

// BEGIN NATURE_VOLS
inline float natFogProfile(float3 p, float4 v0, float4 v1, float4 v2) {
    // The bank rests at full depth on its base. Only a raised bank shows the fade below it.
    float3 q = (p-v0.xyz)/float3(v0.w,v2.z,v1.w);
    return (1.f-smoothstep(.62f,1.f,length(q.xy)))*smoothstep(-.22f,0.f,q.z)
           *exp(-max(q.z,0.f)*2.35f)*(1.f-smoothstep(.75f,1.22f,q.z));
}

// Fast 2-octave density probe for secondary sun/fire self-shadowing (4x cheaper than full multi-octave field).
inline float natVolDensityFast(float3 p, float t, float2 wind, float4 v0, float4 v1, float4 v2, float4 v3) {
    if (v3.w<0.f) return v2.x*natFogProfile(p,v0,v1,v2)*.55f;
    float bits = floor(v3.w+5e-4f);
    float hug = (bits-32.f*floor(bits/32.f))/31.f;
    float tmp2 = floor(bits/1024.f);
    float lipR = 1.f+15.f*((tmp2-64.f*floor(tmp2/64.f))/63.f);
    float dropK = floor(tmp2/64.f)/63.f;
    float H = max(v1.w, .05f);
    if (dropK>.01f) {
        float fall = v0.z-p.z, uF = fall/H;
        if (uF<-.04f || uF>1.12f) return 0.f;
        float ucF = clamp(uF, 0.f, 1.05f), tF = sqrt(max(fall,0.f)*.204f);
        float fLen = length(v1.xy);
        float2 fwd2 = fLen>1e-3f ? v1.xy/fLen : float2(0.f, -1.f);
        float3 fwd = float3(fwd2, 0.f), lat = float3(-fwd2.y, fwd2.x, 0.f);
        float3 ctr = float3(v0.x, v0.y, p.z)+fwd*(fLen*tF*(.78f+.22f*dropK))+float3(wind,0.f)*(pow(ucF,1.9f)*tF*.35f);
        float3 rel = p-ctr;
        float wH = v0.w*lipR+v2.z*pow(max(fall,0.f),.85f)*.55f;
        float tH = v0.w*(.50f+.55f*ucF)+v2.z*pow(max(fall,0.f),.90f)*.65f;
        float r = length(float2(dot(rel,lat)/max(wH,1e-3f), dot(rel,fwd)/max(tH,1e-3f)));
        if (r>1.35f) return 0.f;
        float vLipF = max(abs(v1.z), 3.6f);
        float gEffF = 9.81f*(.45f+.55f*dropK);
        float tDropF = (sqrt(vLipF*vLipF+2.f*gEffF*max(fall,0.f))-vLipF)/gEffF;
        float rS = max(.18f, v0.w*.85f);
        float n = coreGrain(float3(dot(rel,lat)/rS, dot(rel,fwd)/rS, (tDropF-t)*(vLipF*.48f)/(rS*1.8f))+floor(v2.w+5e-4f)*float3(7.1f,13.3f,5.7f));
        return v2.x*smoothstep(1.22f, .18f, r)*(.35f+.90f*n)*smoothstep(-.02f,.06f,uF)*(1.f-smoothstep(.92f,1.08f,uF));
    }
    float speed = max(length(v1.xyz), .25f);
    float3 up = v1.xyz/speed;
    float s = dot(p-v0.xyz, up), u = s/H;
    if (u<-.05f || u>1.05f) return 0.f;
    float uc = clamp(u, 0.f, 1.05f);
    float Rs = v0.w+v2.z*pow(max(s,0.f), .78f);
    float fBendK = v2.y>0.f ? smoothstep(.18f, .72f, uc) : 1.f;
    float3 bend = float3(wind, 0.f)*(max(s,0.f)/speed)*mix(.26f+.74f*pow(uc,.75f), .32f, hug)*fBendK;
    float r = length(p-(v0.xyz+up*s+bend))/max(Rs, 1e-3f);
    if (r>1.65f) return 0.f;
    float3 q = (p-up*(speed*t)-bend*.42f)*(1.65f/max(.55f*Rs+.45f*v0.w, .01f))+floor(v2.w+5e-4f)*float3(17.3f,29.1f,11.7f);
    float n = coreGrain(q);
    return v2.x*smoothstep(.15f,.68f,(1.f-r*.92f)+(n-.46f)*1.3f)*smoothstep(-.05f,.05f,u)*(1.f-smoothstep(.60f,1.02f,u));
}

// Deterministic analytic ray crossing with the falling-water sheet (6 fixed Newton steps, unclipped residual check).
WHOLE inline bool natFallsCross(float3 eye, float3 way, float t0, float t1, float4 v0, float4 v1, float4 v2, float2 wind,
                          float4 lRow, float lipR, float dropK, thread float &sCross, thread float &sHalf,
                          thread float2 &fwd2, thread float3 &nSheet) {
    float fLen = length(v1.xy);
    fwd2 = fLen>1e-3f ? v1.xy/fLen : float2(0.f, -1.f);
    float2 lat2 = float2(-fwd2.y, fwd2.x);
    float H = max(v1.w, .05f);
    float s = .5f*(t0+t1);
    float lP, lA, lS;
    for (int it=0; it<6; ++it) {
        float3 pI = eye+way*s;
        float2 c0 = natFallsKinematics(pI.z, v0, v1, wind, lRow, dropK, fwd2, lP, lA, lS);
        float f0 = dot(pI.xy-c0, fwd2);
        float eps = .04f;
        float3 pE = pI+way*eps;
        float2 c1 = natFallsKinematics(pE.z, v0, v1, wind, lRow, dropK, fwd2, lP, lA, lS);
        float df = (dot(pE.xy-c1, fwd2)-f0)/eps;
        if (abs(df)>1e-4f) s = clamp(s-clamp(f0/df, -4.f, 4.f), t0, t1);
    }
    float3 pC = eye+way*s;
    float fall = v0.z-pC.z, uFall = fall/H;
    if (uFall<0.f || uFall>1.04f) return false;
    float ucF = clamp(uFall, 0.f, 1.04f);
    float2 cC = natFallsKinematics(pC.z, v0, v1, wind, lRow, dropK, fwd2, lP, lA, lS);
    float2 relXY = pC.xy-cC;
    // Strict crossing residual: reject rays that clamped to AABB bounds instead of crossing the actual water sheet.
    if (abs(dot(relXY, fwd2))>.08f) return false;
    float wHalf = v0.w*lipR*(1.f+.18f*lS)+v2.z*pow(max(fall, 0.f), .82f)*.38f;
    if (abs(dot(relXY, lat2))>1.24f*wHalf) return false;
    float thinFactor = 1.f/sqrt(1.f+3.2f*smoothstep(0.f, .24f, ucF));
    float tHalf = v0.w*(.48f*thinFactor+.32f*smoothstep(.12f, .78f, ucF)+.24f*lA)+v2.z*pow(max(fall, 0.f), .78f)*(.18f+.24f*ucF*dropK);
    // Exact sheet surface normal from parabolic launch slope d(ctr)/dz.
    float ez = .08f;
    float2 cUp = natFallsKinematics(pC.z+ez, v0, v1, wind, lRow, dropK, fwd2, lP, lA, lS);
    float2 cDn = natFallsKinematics(pC.z-ez, v0, v1, wind, lRow, dropK, fwd2, lP, lA, lS);
    float dFwdDz = dot(cUp-cDn, fwd2)/(2.f*ez);
    nSheet = normalize(float3(fwd2, -dFwdDz));
    float cosTheta = max(abs(dot(way, nSheet)), .26f);
    sCross = s;
    sHalf = min(tHalf/cosTheta, .5f*(t1-t0));
    return sHalf>1e-4f;
}

// Smooth macro-to-medium Lagrangian plume height for 3D normals and self-shadowing (no sharp V-ridge bubbles).
// Uses exact gravitational travel time tDrop(fall) so dz/dfall = 1/v(fall) > 0 everywhere (zero stationary blob rows).
inline float natFallsHeightFast(float latPos, float dLayer, float fall, float t, float rScale, float seed,
                                float vLip, float gEff, float2 wLat, float breakup) {
    float fallPos = max(fall, 0.f);
    float vFall = sqrt(vLip*vLip+2.f*gEff*fallPos);
    float tDrop = (vFall-vLip)/gEff;
    float zLag = (tDrop-t)*(vLip*.82f);
    float zOut = (tDrop*1.32f-t)*(vLip*.68f);
    float3 qC = float3(latPos/(rScale*1.15f)+wLat.x, dLayer/(rScale*.95f)+wLat.y, zLag/(rScale*1.45f))+seed*float3(7.1f,13.3f,5.7f);
    float3 qP = float3(latPos/(rScale*.68f)+wLat.x*1.25f, dLayer/(rScale*.80f)+wLat.y, zOut/(rScale*1.55f))+seed*float3(17.3f,2.9f,11.7f);
    float c1 = coreGrain(qC);
    float p1 = coreGrain(qP);
    return mix(.76f, .62f*c1+.38f*p1, breakup);
}

// Evaluate falling-water sheet optical density, 3D strand normal, self-shadow, groove AO and color at an analytic layer.
WHOLE inline float natFallsSheetEval(float3 p, float t, float2 wind, float pixFoot, float4 v0, float4 v1, float4 v2, float4 v3,
                               float4 lRow, float lipR, float dropK, float layerSide, float3 nSheet, float3 sunDir,
                               thread float3 &emit, thread float3 &albedo, thread float &g, thread float &airShare,
                               thread float3 &nStrand, thread float &grooveAO, thread float &selfSun) {
    emit = float3(0.f); albedo = v3.xyz; g = .45f; airShare = .5f;
    nStrand = nSheet; grooveAO = 1.f; selfSun = 1.f;
    float H = max(v1.w, .05f), fall = v0.z-p.z, uFall = fall/H;
    if (uFall<0.f || uFall>1.04f) return 0.f;
    float ucF = clamp(uFall, 0.f, 1.02f);
    float seed = floor(v2.w+5e-4f);
    float fLen = length(v1.xy);
    float2 fwd2 = fLen>1e-3f ? v1.xy/fLen : float2(0.f, -1.f);
    float2 lat2 = float2(-fwd2.y, fwd2.x);
    float ledgePush, ledgeAerate, ledgeSplit;
    float2 ctrXY = natFallsKinematics(p.z, v0, v1, wind, lRow, dropK, fwd2, ledgePush, ledgeAerate, ledgeSplit);
    float2 relXY = p.xy-ctrXY;
    float latPos = dot(relXY, lat2), fwdPos = dot(relXY, fwd2);

    float wHalf = v0.w*lipR*(1.f+.18f*ledgeSplit)+v2.z*pow(max(fall, 0.f), .82f)*.38f;
    float thinFactor = 1.f/sqrt(1.f+3.2f*smoothstep(0.f, .24f, ucF));
    float tHalf = v0.w*(.48f*thinFactor+.32f*smoothstep(.12f, .78f, ucF)+.24f*ledgeAerate)+v2.z*pow(max(fall, 0.f), .78f)*(.18f+.24f*ucF*dropK);
    float rx = latPos/max(wHalf, 1e-3f);
    if (abs(rx)>1.16f) return 0.f;

    // Exact Lagrangian gravitational free-fall time from the lip: strictly monotonic in fall (zero stationary points).
    float vLip = max(abs(v1.z), .8f);
    float thin = max(1.f, .26f/v0.w); // Thin water tears sooner, and foam hides what is behind it however thin.
    float gEff = 9.81f*(.45f+.55f*dropK);
    float fallPos = max(fall, 0.f);
    float vFall = sqrt(vLip*vLip+2.f*gEff*fallPos);
    float tDrop = (vFall-vLip)/gEff;
    float zLag  = (tDrop-t)*(vLip*.82f);
    float zOut  = (tDrop*1.32f-t)*(vLip*.68f);
    float zWarp = (tDrop*.90f-t)*(vLip*.48f);

    float rScale = max(.05f, v0.w*.92f);
    float hf = 1.f/(1.f+pow(pixFoot/(rScale*.45f), 2.f));
    float hfFine = 1.f/(1.f+pow(pixFoot/(rScale*.14f), 2.f));

    float splitCarve = 0.f;
    if (ledgeSplit>.05f) {
        float ch = coreGrain(float3(latPos/(wHalf*.44f)+seed*3.1f, zWarp/(rScale*4.2f)+ucF*1.5f, 1.7f));
        splitCarve = saturate(ledgeSplit*.40f)*smoothstep(.54f, .86f, ch)*smoothstep(.12f, .65f, 1.f-abs(rx));
    }

    // One continuous falling-water evolution driven solely by free-fall time tDrop (zero height-switched bands).
    float fallMix = 1.f-exp(-tDrop*2.2f);
    float ledgeLat = smoothstep(.24f, .82f, coreGrain(float3(latPos/(rScale*1.4f)+seed*5.3f, ucF*1.8f, 4.7f)));
    float localLedge = ledgeAerate*(.25f+.75f*ledgeLat);

    // Distinct front/mid/back depth offset so deterministic sheet layers braid with real 3D parallax.
    float dLayer = fwdPos+.28f*layerSide*tHalf;
    float3 qWarp = float3(latPos/(rScale*2.8f), dLayer/(rScale*2.2f), zWarp/(rScale*2.6f))+seed*float3(4.7f,9.1f,3.3f);
    float2 wLat = (float2(coreGrain(qWarp), coreGrain(qWarp+float3(13.7f,5.3f,19.1f)))-.5f)*(.14f+1.05f*fallMix);

    // Smooth cascading curtains (macro billows + medium braided streams + crisp shutter-streaked fine filaments).
    float3 qClump = float3(latPos/(rScale*1.15f)+wLat.x, dLayer/(rScale*.95f)+wLat.y, zLag/(rScale*1.45f))+seed*float3(7.1f,13.3f,5.7f);
    float3 qPlume = float3(latPos/(rScale*.68f)+wLat.x*1.25f, dLayer/(rScale*.80f)+wLat.y, zOut/(rScale*1.55f))+seed*float3(17.3f,2.9f,11.7f);
    float3 qFil   = float3(latPos/(rScale*.24f)+wLat.x*1.85f, dLayer/(rScale*.36f)+wLat.y*1.3f, zLag/(rScale*2.15f))+seed*float3(29.3f,7.7f,13.1f);

    float c1 = coreGrain(qClump), c2 = coreGrain(qClump*float3(2.1f,1.9f,1.35f)+6.7f);
    float p1 = coreGrain(qPlume), p2 = coreGrain(qPlume*float3(2.2f,1.9f,1.40f)+11.3f);
    float f1 = coreGrain(qFil),   f2 = coreGrain(qFil*float3(2.1f,1.8f,1.30f)+19.7f);
    float filStrand = smoothstep(.18f, .86f, .62f*f1+.38f*hfFine*f2);
    float packets   = smoothstep(.16f, .86f, .58f*c1+.26f*hf*c2+.16f*hfFine*filStrand);
    float ropes     = smoothstep(.14f, .86f, .52f*p1+.28f*hf*p2+.20f*hfFine*f1);

    float coreField = .44f*packets+.32f*ropes+.24f*filStrand;
    float rLat = abs(rx);
    float radialEnv = smoothstep(1.14f, .12f, rLat+splitCarve*.78f-.24f*fallMix*(coreField-.45f));
    float sheetMask = radialEnv*smoothstep(0.f, .028f, uFall)*(1.f-smoothstep(.94f, 1.04f, uFall));
    float bodySoft = pow(smoothstep(.10f+.10f*fallMix, .84f, coreField+.18f*(1.f-rLat)), 1.18f);
    float sprayVeil = .09f*fallMix*pow(saturate(1.f-rLat*.90f), 1.6f)*smoothstep(.14f, .76f, p1*.6f+f1*.4f);
    float waterThick = sheetMask*mix(.86f, saturate(bodySoft+sprayVeil), fallMix);
    if (waterThick<=.003f) return 0.f;

    // One unified 3D strand normal from the parabolic trajectory slope nSheet plus continuous macro-plume relief.
    float hC = mix(.76f, .62f*c1+.38f*p1, fallMix);
    float epsLat = max(.11f, min(.24f, .52f*rScale+.45f*pixFoot));
    float epsZ   = max(.18f, min(.42f, .82f*rScale+.55f*pixFoot));
    float hLat = natFallsHeightFast(latPos+epsLat, dLayer, fall, t, rScale, seed, vLip, gEff, wLat, fallMix);
    float hDn  = natFallsHeightFast(latPos, dLayer, fall+epsZ, t, rScale, seed, vLip, gEff, wLat, fallMix);
    float dhLat = clamp((((hLat-hC)/epsLat)*(.24f+.86f*fallMix)+(.22f*(f1-.5f)*hfFine))*sheetMask, -1.55f, 1.55f);
    float dhDn  = clamp((((hDn-hC)/epsZ)*(.22f+.80f*fallMix)+(.10f*(f2-.5f)*hfFine))*sheetMask, -1.35f, 1.35f);
    nStrand = normalize(nSheet-float3(lat2, 0.f)*dhLat+float3(0.f, 0.f, dhDn));

    // Strand-aware sun self-shadow: thicker neighboring curtains toward the sun cast broad soft shadow across troughs.
    float sunProbe = max(.28f, 1.15f*rScale);
    float hSun = natFallsHeightFast(latPos+dot(sunDir.xy, lat2)*sunProbe, dLayer+dot(sunDir.xy, fwd2)*sunProbe*.60f,
                                    fall-sunDir.z*sunProbe, t, rScale, seed, vLip, gEff, wLat, fallMix);
    float ridgeOcc = saturate((hSun-hC+.07f)*2.7f)*smoothstep(.10f, .54f, hSun)*sheetMask;
    float layerDepth = saturate(.50f+.50f*layerSide);
    selfSun = exp(-ridgeOcc*1.95f)*mix(.34f, 1.f, layerDepth);
    grooveAO = mix(.30f, 1.f, smoothstep(.20f, .80f, hC))*mix(.45f, 1.f, layerDepth);

    // One quantity: entrained air. Zero at the edge (tDrop == 0), growing steadily with fall time at each strand's own pace.
    float frontRelief = saturate(.44f+.48f*layerSide);
    float packetCrest = saturate((.56f*packets+.44f*filStrand)*frontRelief*(.42f+.58f*smoothstep(.16f, .86f, waterThick))+localLedge*.36f);
    float strandPace = .38f+1.18f*(.52f*packets+.24f*ropes+.24f*filStrand)+.65f*localLedge;
    float airBody = saturate(1.f-exp(-tDrop*dropK*(1.95f*sqrt(thin)*strandPace)));

    // Little air: clear water darkening rock slightly behind it. More air: the same water turns white.
    float clearSigma = .38f*waterThick;
    float foamSigma  = v2.x*thin*(.34f+.96f*airBody)*waterThick;
    float sig = mix(clearSigma, foamSigma, smoothstep(.04f, .52f, airBody))*smoothstep(.004f, .055f, waterThick);

    airShare = min(.98f, airBody);
    float3 darkClear = float3(.035f, .040f, .045f);
    float3 midBody   = float3(.44f, .47f, .50f);
    float3 whiteEdge = v3.xyz;
    float bodyRamp  = smoothstep(.04f, .44f, airShare*(.45f+.75f*waterThick));
    float crestRamp = smoothstep(.56f, .92f, packetCrest)*smoothstep(.30f, .78f, waterThick)*smoothstep(.24f, .60f, airBody);
    albedo = mix(mix(darkClear, midBody, bodyRamp), whiteEdge, crestRamp);
    g = mix(.82f, .34f, airShare);

    if (v2.y>0.f) {
        float k = v2.y*waterThick*(1.10f-.46f*ucF);
        emit = float3(1.25f*k, .28f*k*k, .032f*pow(max(k-.40f, 0.f), 3.f))*2.35f;
    }
    return sig;
}

// Smooth translucent base mist across the full plunge width (in front of and behind lower falls; zero high-freq grain).
inline float natFallsMistEval(float3 p, float t, float2 wind, float dtStep, float4 v0, float4 v1, float4 v2, float4 lRow,
                              float lipR, float dropK, float3 mBase, float3 mRad, float wBot, float tBot, float2 fwd2, float2 lat2) {
    float H = max(v1.w, .05f), fall = v0.z-p.z, uFall = fall/H;
    if (uFall<.62f || uFall>1.16f) return 0.f;
    float ucF = clamp(uFall, 0.f, 1.06f);
    float seed = floor(v2.w+5e-4f);
    float3 mRel = p-mBase;
    float latM = dot(mRel.xy, lat2), fwdM = dot(mRel.xy, fwd2);
    float zRel = mRel.z-.30f*mRad.z;
    float rMist = length(float3(latM/mRad.x, fwdM/mRad.y, zRel/mRad.z));
    if (rMist>=1.f) return 0.f;
    float hf = 1.f/(1.f+pow(dtStep/max(.30f, v0.w*.85f), 2.f));
    // Mist spans the entire foot width, thickest in the center where the most water lands.
    float acrossWt = .44f+.56f*exp(-pow(latM/max(wBot*.95f, .6f), 2.f));
    float mistMask = smoothstep(.64f, .90f, ucF)*(1.f-smoothstep(.99f, 1.15f, uFall));
    float3 mistDrift = float3(wind, 0.f)*(.22f*ucF);
    float3 qm = (p-mistDrift*.45f-float3(0.f, 0.f, .52f*t))*(.74f/max(mRad.y*.46f, .65f))+seed*11.3f;
    float nm = .72f*coreGrain(qm)+.28f*hf*coreGrain(qm*1.9f+7.f);
    float envM = pow(saturate(1.f-rMist), 1.85f);
    float mistD = mistMask*envM*acrossWt*smoothstep(.12f, .76f, nm+.30f*(1.f-rMist))*.24f;
    return v2.x*mistD;
}

// Unified continuous volume law: fire, campfire, inferno, smoke (no cone edge), steam, dust and fog.
WHOLE inline float natVolumeField(float3 p, float t, float2 wind, float dtStep, float4 v0, float4 v1, float4 v2, float4 v3, float4 ledgeRow,
                            thread float3 &emit, thread float3 &albedo, thread float &g, thread float &airShare) {
    emit = float3(0.f); albedo = v3.xyz; airShare = 1.f;
    if (v3.w<0.f) {
        g = clamp(-v3.w, .02f, .95f);
        float prof = natFogProfile(p,v0,v1,v2);
        if (prof<=0.f) return 0.f;
        float hz = (p.z-v0.z)/v1.w;
        float3 q = p*(.85f/max(v1.w,.6f))-float3(wind*(.22f*t)+float2(.06f*t,.03f*t),.03f*t)+floor(v2.w+5e-4f)*13.7f;
        float hf = 1.f/(1.f+pow(dtStep*2.2f/max(v1.w,.6f), 2.f));
        float n = .58f*coreGrain(q)+.30f*coreGrain(q*2.17f+7.1f)+.12f*hf*coreGrain(q*4.2f+19.3f);
        return v2.x*prof*smoothstep(.30f,.78f,n+.18f*(1.f-saturate(hz)));
    }
    g = clamp(fract(v3.w), .02f, .95f);
    float bits = floor(v3.w+5e-4f);
    float hug   = (bits-32.f*floor(bits/32.f))/31.f;
    float tmp1  = floor(bits/32.f);
    float wispK = (tmp1-32.f*floor(tmp1/32.f))/31.f;
    float tmp2  = floor(tmp1/32.f);
    float dropK = floor(tmp2/64.f)/63.f;
    if (dropK>.01f) return 0.f; // Falling water is evaluated analytically via natFallsCross + soft foot mist.
    float seed  = floor(v2.w+5e-4f), sootK = clamp(fract(v2.w), .02f, .98f);

    float speed = max(length(v1.xyz), .25f), H = max(v1.w, .05f);
    float3 up = v1.xyz/speed;
    float s = dot(p-v0.xyz, up), u = s/H;
    if ((hug>.5f && p.z<v0.z-.14f*v0.w) || u<-.06f || u>1.08f) return 0.f;
    float uc = clamp(u, 0.f, 1.05f);
    float3 s1 = brushAxis(up), s2 = cross(up, s1);

    // Buoyant plumes (smoke, fire, chimney, steam, dust):
    // Keep hot flames standing upright in light wind near the wood; cooler smoke above bends gently with the wind.
    float Rs0 = v0.w+v2.z*pow(max(s, 0.f), .78f);
    float phP = uc*6.2f-1.85f*t*speed/max(H,.4f)+seed*2.3f;
    float puffN = .5f+.30f*sin(phP)+.20f*cos(phP*1.73f+1.1f);
    float Rs = Rs0*(.72f+.56f*puffN);
    float fBendK = v2.y>0.f ? smoothstep(.18f, .72f, uc) : 1.f;
    float3 bend = float3(wind, 0.f)*(max(s,0.f)/speed)*mix(.26f+.74f*pow(uc,.75f), .32f, hug)*fBendK;
    float phW = uc*4.8f-1.45f*t*speed/max(H,.35f)+seed*3.7f;
    float2 wander = float2(.62f*sin(phW)+.38f*cos(phW*1.61f+2.1f), .62f*cos(phW*1.17f+1.3f)+.38f*sin(phW*1.87f));
    float amp = mix(.22f+.48f*uc, .26f+.62f*uc, wispK)*Rs0*(v2.y>0.f ? (.35f+.65f*fBendK) : 1.f);
    float3 rv = p-(v0.xyz+up*s+bend+amp*(wander.x*s1+wander.y*s2));
    rv.z *= (1.f+.52f*hug);
    float dist = length(rv), r = dist/max(Rs, 1e-3f);
    if (r>mix(1.78f, 2.05f, wispK)) return 0.f;

    float qScale = mix(1.55f, 2.60f, wispK)/max(.55f*Rs0+.45f*v0.w, .01f);
    float hf = 1.f/(1.f+pow(dtStep*qScale*1.55f, 2.f)); // Nyquist band-limit prevents sub-step dot grain!
    float3 q = (p-up*(speed*t)-bend*.42f)*qScale+seed*float3(17.3f,29.1f,11.7f);
    float lobe = coreGrain(q*.44f+float3(7.3f, 15.1f, 3.9f)); // coarse cauliflower lobes breaking the silhouette
    float wWarp = lobe-.5f;
    q += float3(wWarp, coreGrain(q*.48f+31.7f)-.5f, .55f*wWarp)*mix(1.55f, 2.20f, wispK);
    float g1 = coreGrain(q), g2 = coreGrain(q*2.25f+5.7f);
    float r1 = 1.f-abs(2.f*g1-1.f), r2 = 1.f-abs(2.f*g2-1.f);
    float billow = mix(r1, .64f*r1+.36f*r2, hf), fbm = mix(g1, .66f*g1+.34f*g2, hf);
    float axial = smoothstep(mix(-.05f, -.005f, wispK), .05f, u)*(1.f-smoothstep(.54f, 1.02f, u));
    float flameSoot = 1.f;
    if (v2.y>0.f) {
        float ftop = mix(.34f, .48f, sootK), uf = uc/ftop;
        if (uf<1.12f) {
            // Upright buoyant flame coordinate (only gentle tip sway, never lying sideways in light wind).
            float3 fBend = float3(wind, 0.f)*(.07f*v1.w*pow(saturate(uf), 2.1f));
            float3 rvF = p-(v0.xyz+up*s+fBend+(.10f*v0.w*saturate(uf))*(wander.x*s1+wander.y*s2));
            float distF = length(rvF);
            float fScale = 2.85f/max(v0.w, .02f);
            float fhf = 1.f/(1.f+pow(dtStep*fScale*1.45f, 2.f));
            float3 qf = (p-up*(1.95f*speed*t)-fBend*.35f)*fScale+seed*23.1f;
            float fwx = coreGrain(qf*.58f)-.5f, fwy = coreGrain(qf*.58f+19.3f)-.5f;
            qf += float3(fwx, fwy, .40f*(fwx-fwy))*1.35f;
            // Narrowing licking tongues that pinch off small detached flickers and extinguish cleanly within one flame height.
            float tg1 = pow(1.f-abs(2.f*coreGrain(qf)-1.f), 2.35f);
            float tg2 = pow(1.f-abs(2.f*coreGrain(qf*2.3f+9.1f)-1.f), 1.85f);
            float tongues = mix(tg1, .68f*tg1+.32f*tg2, fhf);
            float pinch = smoothstep(.32f, .78f, coreGrain(qf*float3(1.1f,1.1f,.75f)+float3(3.1f,11.7f,5.3f)));
            float taperR = v0.w*max(.07f, .96f*pow(saturate(1.f-uf*.96f), .72f));
            float rf = distF/max(taperR, 1e-3f);
            float tipBreak = mix(1.f, .35f+1.05f*pinch, smoothstep(.42f, .88f, uf));
            float T = v2.y*(1.f-smoothstep(.05f, .98f, uf))*smoothstep(1.06f, .06f, rf)*(.16f+1.52f*tongues)*tipBreak;
            if (T>.34f && u>-.02f) {
                // Crisp edge near the wood; physical blackbody ramp: deep orange-red -> amber -> golden-yellow -> small warm core.
                float tn = saturate((T-.34f)/1.05f);
                float3 deepRed = float3(.80f, .085f, .004f);
                float3 amber   = float3(1.42f, .34f,  .018f);
                float3 gold    = float3(1.92f, .86f,  .095f);
                float3 coreW   = float3(2.30f, 1.58f, .58f);
                float3 bb = tn<.36f ? mix(deepRed, amber, tn/.36f)
                          : (tn<.76f ? mix(amber, gold, (tn-.36f)/.40f)
                                     : mix(gold, coreW, pow((tn-.76f)/.24f, 1.6f)));
                float heart = (1.f-smoothstep(.04f, .26f, uf))*(1.f-smoothstep(.08f, .38f, rf));
                bb = mix(min(bb, gold), bb, heart);
                float sharpEdge = smoothstep(.34f, .44f, T)*smoothstep(-.02f, .025f, u);
                emit = bb*mix(1.05f, 1.60f, sootK)*sharpEdge;
            }
            // Woodsmoke rises continuously right out of the flickering flame tips with zero gap.
            flameSoot = mix(.04f, sootK*mix(.62f, 1.f, smoothstep(.55f, .92f, sootK)), smoothstep(.95f, .16f, T))
                      * smoothstep(mix(.09f, .04f, sootK), mix(.24f, .16f, sootK), uc);
        } else {
            flameSoot = sootK*mix(.62f, 1.f, smoothstep(.55f, .92f, sootK));
        }
    }
    float turb = mix(.68f*billow+.32f*fbm, .78f*billow+.22f*fbm, sootK);
    float erosion = (.54f*(lobe-.49f)+.46f*(turb-.47f))*(1.65f+1.15f*uc);
    float plumeD = pow(smoothstep(.02f, .66f, (1.f-r*.86f)+erosion), 1.38f)*flameSoot;
    float ribbon = pow(r1,1.75f)*(.52f+.82f*r2);
    float wispD = (1.f-.52f*uc)*smoothstep(.12f,.66f,(1.f-r*.90f)+1.28f*(ribbon-.38f));
    float dens = mix(plumeD, wispD, wispK)*axial;
    return dens>1e-4f ? v2.x*dens : 0.f;
}

// Branchless compact AABB for volumes (keeps coreSurface shadow probes lean for Metal compiler).
WHOLE inline bool natVolumeHit(float3 eye, float3 way, float limit, float2 wind, float4 v0, float4 v1, float4 v2, float4 v3,
                         thread float &t0, thread float &t1) {
    float3 bmin, bmax; bool slab = v3.w<0.f;
    if (slab) {
        bmin = v0.xyz+float3(-v0.w, -v2.z, -.25f*v1.w);
        bmax = v0.xyz+float3(v0.w, v2.z, 1.22f*v1.w);
    } else {
        float bits = floor(v3.w+5e-4f);
        float hug = (bits-32.f*floor(bits/32.f))/31.f;
        float tmp1 = floor(bits/32.f), wispK = (tmp1-32.f*floor(tmp1/32.f))/31.f;
        float tmp2 = floor(tmp1/32.f), lipR = 1.f+15.f*((tmp2-64.f*floor(tmp2/64.f))/63.f), dropK = floor(tmp2/64.f)/63.f;
        float speed = max(length(v1.xyz), .25f), H = max(v1.w, .05f);
        float tBot = sqrt(H*.204f);
        float3 top = dropK>.01f
            ? float3(v0.x, v0.y, v0.z-1.15f*H)+float3(v1.xy, 0.f)*tBot+float3(wind, 0.f)*(.55f*tBot)
            : v0.xyz+(v1.xyz/speed)*H+float3(wind, 0.f)*(H/speed)*mix(.95f, .35f, hug);
        float rmax = (v0.w*max(lipR, 1.f)+v2.z*pow(H, .82f))*mix(1.85f, 2.10f, wispK)+.18f*H;
        bmin = min(v0.xyz, top)-rmax; bmax = max(v0.xyz, top)+rmax;
    }
    float3 sw = float3(abs(way.x)<1e-6f ? (way.x<0.f ? -1e-6f : 1e-6f) : way.x,
                       abs(way.y)<1e-6f ? (way.y<0.f ? -1e-6f : 1e-6f) : way.y,
                       abs(way.z)<1e-6f ? (way.z<0.f ? -1e-6f : 1e-6f) : way.z);
    float3 inv = 1.f/sw, a = (bmin-eye)*inv, b = (bmax-eye)*inv, lo = min(a,b), hi = max(a,b);
    t0 = max(max(lo.x, max(lo.y, lo.z)), 0.f); t1 = min(min(hi.x, min(hi.y, hi.z)), limit);
    return t1>t0;
}

// Analytic smooth oriented-box + parabolic-sheet / cylinder tightening used only in air-pass volume marching.
WHOLE inline bool natVolumeRefine(float3 eye, float3 way, float2 wind, float4 v0, float4 v1, float4 v2, float4 v3,
                            thread float &t0, thread float &t1) {
    if (v3.w<0.f) {
        // Start the limited march at the bank, even when a corner of its box is wider than the march.
        float2 radii = float2(v0.w,v2.z), o = (eye.xy+way.xy*t0-v0.xy)/radii, d = way.xy/radii;
        float a = dot(d,d), b = dot(o,d), c = dot(o,o)-1.f;
        if (a<1e-16f) return c<0.f;
        float disc = b*b-a*c;
        if (disc<=0.f) return false;
        float sq = sqrt(disc);
        t1 = min(t1,t0+(-b+sq)/a);
        t0 += max(0.f,(-b-sq)/a);
        return t1>t0;
    }
    float bits = floor(v3.w+5e-4f);
    float tmp2 = floor(bits/1024.f);
    float lipR = 1.f+15.f*((tmp2-64.f*floor(tmp2/64.f))/63.f);
    float dropK = floor(tmp2/64.f)/63.f;
    float H = max(v1.w, .05f);
    if (dropK>.01f) {
        // First clip tightly in Z to [v0.z - 1.17*H, v0.z + 0.05*H] so sky/ground pixels reject immediately.
        float zLo = v0.z-1.17f*H, zHi = v0.z+.05f*H;
        if (abs(way.z)>1e-6f) {
            float za = (zLo-eye.z)/way.z, zb = (zHi-eye.z)/way.z;
            t0 = max(t0, min(za, zb)); t1 = min(t1, max(za, zb));
            if (t1<=t0) return false;
        } else if (eye.z<zLo || eye.z>zHi) return false;
        // Smooth analytic parabolic-sheet bracket: collapses AABB down to the actual ~2.5 m water sheet above the plunge pool!
        float fLen = length(v1.xy);
        float2 fwd2 = fLen>1e-3f ? v1.xy/fLen : float2(0.f, -1.f);
        float2 lat2 = float2(-fwd2.y, fwd2.x);
        float tMid = .5f*(t0+t1);
        float3 pM = eye+way*tMid;
        float fallM = clamp(v0.z-pM.z, 0.f, H), uM = fallM/H;
        float uEndMax = max((v0.z-(eye.z+way.z*t0))/H, (v0.z-(eye.z+way.z*t1))/H);
        float mistBlend = smoothstep(.62f, .82f, max(uM, uEndMax));
        float tF = sqrt(max(fallM, .04f)*.204f);
        float lPush = min(2.0f, .18f*H)*uM;
        float2 ctrXY = v0.xy+fwd2*(fLen*tF+lPush)+wind*(pow(uM, 1.9f)*tF*.45f);
        float fM = dot(pM.xy-ctrXY, fwd2);
        float dLaunchDz = -(fLen*.102f/max(tF, .25f)+min(2.0f, .18f*H)/H);
        float dfdt = dot(way.xy, fwd2)-way.z*dLaunchDz;
        float tSheet = v0.w*(1.05f+.65f*uM)+v2.z*pow(max(fallM, 0.f), .90f)*.90f+.65f+min(1.4f, .12f*H)*uM;
        float tMist = v0.w*1.65f+v2.z*pow(H, .90f)*1.15f+2.10f;
        float halfT = mix(tSheet, tMist, mistBlend);
        if (abs(dfdt)>.12f) {
            float tHit = tMid-fM/dfdt;
            float dtH = halfT/abs(dfdt);
            t0 = max(t0, tHit-dtH);
            t1 = min(t1, tHit+dtH);
            if (t1<=t0) return false;
        }
        tMid = .5f*(t0+t1); pM = eye+way*tMid;
        fallM = clamp(v0.z-pM.z, 0.f, H); uM = fallM/H;
        float wSheet = (v0.w*lipR*1.40f+v2.z*pow(max(fallM, 0.f), .85f)*.55f)*mix(1.22f, 1.72f, mistBlend)+.45f;
        float lM = dot(pM.xy-ctrXY, lat2), dldt = dot(way.xy, lat2);
        if (abs(dldt)>.08f) {
            float tL = tMid-lM/dldt, dtL = wSheet/abs(dldt);
            t0 = max(t0, tL-dtL); t1 = min(t1, tL+dtL);
            if (t1<=t0) return false;
        } else if (abs(lM)>wSheet) return false;
    } else if ((t1-t0)>3.5f*v0.w) {
        // Match full downwind plume bend and generous radius so drifting upper smoke is never clipped to a straight edge.
        float speed = max(length(v1.xyz), .25f);
        float3 up = v1.xyz/speed;
        float hug = (bits-32.f*floor(bits/32.f))/31.f;
        float wDrift = length(wind)*(H/speed);
        float3 axis = normalize(up*H+float3(wind, 0.f)*(H/speed)*mix(.72f, .30f, hug));
        float rCyl = (v0.w+v2.z*pow(H, .78f))*2.45f+.42f*wDrift;
        float3 oc = eye-v0.xyz;
        float3 dP = way-axis*dot(way, axis), oP = oc-axis*dot(oc, axis);
        float A = dot(dP, dP), B = dot(oP, dP), C = dot(oP, oP)-rCyl*rCyl;
        if (A>1e-6f) {
            float disc = B*B-A*C;
            if (disc<=0.f) return false;
            float sq = sqrt(disc);
            t0 = max(t0, (-B-sq)/A);
            t1 = min(t1, (-B+sq)/A);
            if (t1<=t0) return false;
        }
    }
    return t1>t0;
}

inline float natureVolumeShadow(float3 p, float3 sunDir, constant CoreView &view) {
    float4 hdr = natRow(view, 0);
    int vStart = 8+int(hdr.y+.5f), count = min(int(hdr.z+.5f), 16);
    if (count<=0 || sunDir.z<-.04f || view.directionAndPower.w<.02f) return 1.f;
    float t = view.zenithAndTime.w; float2 wind = view.climate.xy; float tau = 0.f;
    for (int i=0; i<count && tau<3.2f; ++i) {
        float4 v0 = natRow(view, vStart+4*i), v1 = natRow(view, vStart+4*i+1), v2 = natRow(view, vStart+4*i+2), v3 = natRow(view, vStart+4*i+3);
        float t0, t1;
        if (v3.w<0.f || !natVolumeHit(p, sunDir, 400.f, wind, v0, v1, v2, v3, t0, t1)) continue;
        float dt = (t1-t0)*(1.f/3.f);
        for (int k=0; k<3; ++k) tau += natVolDensityFast(p+sunDir*(t0+(float(k)+.5f)*dt), t, wind, v0, v1, v2, v3)*dt;
    }
    return exp(-tau*1.45f);
}

inline float3 natAmbientLight(float3 p, constant CoreView &view) {
    float4 bolt = natRow(view, 7);
    float3 amb = view.sunlightAndAmbient.w*mix(pow(max(view.horizonAndFog.xyz,float3(0.f)),float3(2.2f))*.48f+.14f, float3(.72f,.84f,1.04f), .5f);
#if ASHEN_GL
    if (view.daylight.x>0.f) amb = coreDaylight(p, float3(0.f,0.f,1.f), 0.f);
#else
    if (ASHEN_SOLAR) amb = coreDaylight(p, float3(0.f,0.f,1.f), 0.f, view);
#endif
    return amb+float3(.45f,.58f,.92f)*(bolt.w*.45f);
}

WHOLE inline void natVolumesMarch(float3 eye, float3 way, float away, float2 pixel, float turn, bool mirrored,
                            constant CoreView &view
#if !ASHEN_GL
                            , CoreShadow shadow
#if ASHEN_RT
                            , CoreWorld sceneAS, const device CoreObject *mesh
#endif
#endif
                            , thread float3 &scatter, thread float &trans) {
    float4 hdr = natRow(view, 0);
    int vStart = 8+int(hdr.y+.5f), count = min(int(hdr.z+.5f), 16);
    if (count<=0) return;
    float t = view.zenithAndTime.w, cap = min(away, 2500.f);
    float2 wind = view.climate.xy;
    int plumeIds[16], nPlumes = 0, fallIds[16], nFalls = 0;
    float pT0[16], pT1[16], fT0[16], fT1[16];
    for (int i=0; i<count; ++i) {
        float t0, t1;
        float4 v0 = natRow(view, vStart+4*i), v1 = natRow(view, vStart+4*i+1), v2 = natRow(view, vStart+4*i+2), v3 = natRow(view, vStart+4*i+3);
        if (v3.w>=65536.f) {
            // Unclipped AABB so natFallsCross solves the true sheet crossing before clipping against foreground rock/water.
            if (natVolumeHit(eye, way, 2500.f, wind, v0, v1, v2, v3, t0, t1) && t0<away) {
                fallIds[nFalls] = i; fT0[nFalls] = t0; fT1[nFalls] = t1; ++nFalls;
            }
        } else if (natVolumeHit(eye, way, cap, wind, v0, v1, v2, v3, t0, t1) &&
                   natVolumeRefine(eye, way, wind, v0, v1, v2, v3, t0, t1)) {
            if (v3.w<0.f) t1 = min(t1, t0+140.f);
            plumeIds[nPlumes] = i; pT0[nPlumes] = t0; pT1[nPlumes] = t1; ++nPlumes;
        }
    }
    if (nPlumes==0 && nFalls==0) return;
    for (int a=0; a<nPlumes-1; ++a) for (int b=a+1; b<nPlumes; ++b) if (pT0[b]<pT0[a]) {
        int ti = plumeIds[a]; plumeIds[a] = plumeIds[b]; plumeIds[b] = ti;
        float f0 = pT0[a]; pT0[a] = pT0[b]; pT0[b] = f0; float f1 = pT1[a]; pT1[a] = pT1[b]; pT1[b] = f1;
    }
    int nLamps = int(view.room.x);
    int hdrFlags = int(hdr.w+.5f);
    int ledgeBase = vStart+4*count+((hdrFlags&1)!=0 ? 256 : 0);
    bool hasLedges = (hdrFlags&2)!=0;
    float jitter = natNoise(pixel, turn, view.shutter.w);
    float camFy = length(float3(view.camera[0][1], view.camera[1][1], view.camera[2][1]))*.5f*max(view.viewportAndFlags.y, 360.f);

    // Falling water: split soft foot mist around the analytic sheet (near mist IN FRONT -> 3 braided 3D-shaded sheet layers -> far mist BEHIND).
    for (int fi=0; fi<nFalls && trans>.03f; ++fi) {
        int idx = fallIds[fi];
        float4 v0 = natRow(view, vStart+4*idx), v1 = natRow(view, vStart+4*idx+1), v2 = natRow(view, vStart+4*idx+2), v3 = natRow(view, vStart+4*idx+3);
        float4 lRow = hasLedges ? natRow(view, ledgeBase+idx) : float4(0.f);
        float bits = floor(v3.w+5e-4f);
        float tmp2 = floor(bits/1024.f);
        float lipR = 1.f+15.f*((tmp2-64.f*floor(tmp2/64.f))/63.f);
        float dropK = floor(tmp2/64.f)/63.f;
        float t0 = fT0[fi], t1 = fT1[fi];
        float H = max(v1.w, .05f);
        float3 segMid = eye+way*(.5f*(t0+min(t1, away)));
        float3 baseAmb = natAmbientLight(segMid, view);
#if ASHEN_GL
        CoreEmitter src = coreEmitter(segMid-view.cameraOrigin.xyz);
#else
        CoreEmitter src = coreEmitter(segMid, view);
#endif
        bool hasSun = max(src.energy.r, max(src.energy.g, src.energy.b))>1e-4f;

        // Analytic sheet crossing (unclipped by foreground depth, then strictly clipped to [t0, away]).
        float sCross = away, sHalf = 0.f; float2 fwd2; float3 nSheet = float3(0.f, -1.f, 0.f);
        bool hitSheet = natFallsCross(eye, way, t0, t1, v0, v1, v2, wind, lRow, lipR, dropK, sCross, sHalf, fwd2, nSheet);
        float sEnter = hitSheet ? max(t0, sCross-sHalf) : away;
        float sExit  = hitSheet ? min(away, min(t1, sCross+sHalf)) : 0.f;
        hitSheet = hitSheet && (sExit>sEnter+1e-4f);

        // Full-width foot mist ellipsoid centered on plunge impact (both in front of and behind lower falls).
        float lPb, lAb, lSb;
        float fLenB = length(v1.xy);
        float2 fwdB = fLenB>1e-3f ? v1.xy/fLenB : float2(0.f, -1.f);
        float2 latB = float2(-fwdB.y, fwdB.x);
        float2 cBot = natFallsKinematics(v0.z-H, v0, v1, wind, lRow, dropK, fwdB, lPb, lAb, lSb);
        float3 mBase = float3(cBot+wind*.10f, v0.z-H);
        float wBot = v0.w*lipR*(1.f+.18f*lSb)+v2.z*pow(H, .82f)*.38f;
        float tBot = v0.w*(.48f/sqrt(4.2f)+.32f+.24f*lAb)+v2.z*pow(H, .78f)*(.18f+.24f*dropK);
        float low = min(1.f, H/6.5f); // A small fall throws up a small mist.
        float3 mRad = float3(max(wBot*1.70f, 1.6f*low), max(tBot*2.6f+1.8f*low, 2.2f*low), max(.32f*H, 2.1f*low));
        float3 mCtr = mBase+float3(0.f, 0.f, .30f*mRad.z);
        float3 oc = eye-mCtr;
        float3 oE = float3(dot(oc.xy, latB)/mRad.x, dot(oc.xy, fwdB)/mRad.y, oc.z/mRad.z);
        float3 dE = float3(dot(way.xy, latB)/mRad.x, dot(way.xy, fwdB)/mRad.y, way.z/mRad.z);
        float eA = dot(dE, dE), eB = dot(oE, dE), eC = dot(oE, oE)-1.f;
        float eDisc = eB*eB-eA*eC;
        bool hitMist = false;
        float m0 = 0.f, m1 = 0.f;
        float3 mistLit = float3(0.f);
        if (eDisc>0.f && eA>1e-6f) {
            float eSq = sqrt(eDisc);
            m0 = max(0.f, (-eB-eSq)/eA);
            m1 = min(away, (-eB+eSq)/eA);
            if (m1>m0+1e-4f) {
                hitMist = true;
                float mVis = 1.f;
                if (hasSun) {
                    float3 pM = eye+way*(.5f*(m0+m1));
#if ASHEN_GL
                    mVis = corePlainSun(pM-view.cameraOrigin.xyz);
#else
                    mVis = corePlainSun(pM, view, shadow);
#endif
                }
                float hgM = .079577f*(1.f-.30f*.30f)/pow(max(1.f+.09f-.60f*dot(way, src.direction), 1e-3f), 1.5f);
                mistLit = baseAmb*.76f+(hasSun ? src.energy*(mVis*(.14f+.75f*hgM)) : float3(0.f));
            }
        }

        // Stage 1: near foot mist IN FRONT OF the sheet center sCross (deterministic midpoints -> zero salt-and-pepper foot grain).
        if (hitMist && trans>.03f) {
            float n0 = m0, n1 = hitSheet ? min(m1, sCross) : m1;
            if (n1>n0+1e-4f) {
                int nSteps = hitSheet ? (mirrored ? 2 : 4) : (mirrored ? 4 : 8);
                float nDt = (n1-n0)/float(nSteps);
                for (int ms=0; ms<nSteps && trans>.03f; ++ms) {
                    float3 pm = eye+way*(n0+(float(ms)+.5f)*nDt);
                    float sigM = natFallsMistEval(pm, t, wind, nDt, v0, v1, v2, lRow, lipR, dropK, mBase, mRad, wBot, tBot, fwdB, latB);
                    if (sigM>1e-4f) {
                        float stepT = exp(-sigM*nDt);
                        scatter += trans*(v3.xyz*mistLit)*(1.f-stepT);
                        trans *= stepT;
                    }
                }
            }
        }

        // Stage 2: three deterministic analytic sheet layers lit by 3D strand normals, groove AO and strand self-shadow.
        if (hitSheet && trans>.03f) {
            float depthSpan = sExit-sEnter;
            float sideSign = dot(way.xy, fwd2)<0.f ? 1.f : -1.f;
            float pixFoot = sCross/max(camFy, 180.f);
            float probe = max(.36f, 1.55f*v0.w);
            for (int layer=0; layer<3 && trans>.03f; ++layer) {
                float sL = mix(sEnter, sExit, natSheetAt[layer]);
                float dL = (1.f/3.f)*depthSpan;
                float3 pL = eye+way*sL;
                float3 emit, alb, nStrand; float g, airS, grooveAO, selfSun;
                float lSide = natSheetSide[layer]*sideSign;
                float sig = natFallsSheetEval(pL, t, wind, pixFoot, v0, v1, v2, v3, lRow, lipR, dropK, lSide, nSheet, src.direction,
                                              emit, alb, g, airS, nStrand, grooveAO, selfSun);
                if (sig<=1e-4f && max(emit.r, max(emit.g, emit.b))<=1e-4f) continue;
                float hFrac = 1.f-clamp((v0.z-pL.z)/H, 0.f, 1.f);
                float skyHem = .42f+.58f*saturate(nStrand.z*.65f+.52f);
                float3 inLight = baseAmb*((.56f+.44f*hFrac)*skyHem*grooveAO*(.38f+.62f*trans));
                float sunVis = 0.f;
                if (hasSun) {
#if ASHEN_GL
                    sunVis = corePlainSun(pL-view.cameraOrigin.xyz);
#else
                    sunVis = corePlainSun(pL, view, shadow);
#endif
                    if (sunVis>0.f) {
                        float ndotl = dot(nStrand, src.direction);
                        float sunWrap = saturate((ndotl+.12f)/1.12f);
                        float crestDir = pow(saturate(ndotl), 2.4f);
                        float hg = .079577f*(1.f-g*g)/pow(max(1.f+g*g-2.f*g*dot(way, src.direction), 1e-3f), 1.5f);
                        float scatterSun = mix(.52f*hg+.09f, .14f*sunWrap+.68f*crestDir+.06f*hg, smoothstep(.12f, .62f, airS));
                        // Subtle warm multiple-scattering bounce inside aerated foam neutralizes baby-blue sky tint in shadows.
                        float multiBounce = .045f*airS*(.28f+.72f*selfSun);
                        inLight += src.energy*(sunVis*(selfSun*scatterSun+multiBounce));
                    }
                }
                if (nLamps>0) {
                    for (int li=0; li<min(nLamps, 4); ++li) {
                        CoreLamp L = view.lamps[li];
                        float far2; float3 q = lampPoint(L, pL, .5f, .5f, far2);
                        float3 dl = q-pL; float d2 = max(dot(dl, dl), .04f); float3 ldir = dl*rsqrt(d2);
                        float3 le = lampLight(L, ldir, max(far2, .04f));
                        if (max(le.r, max(le.g, le.b))>.003f) {
                            float lWrap = saturate((dot(nStrand, ldir)+.28f)/1.28f);
                            inLight += le*(.45f*lWrap+.08f)*exp(-sig*probe*.45f);
                        }
                    }
                }
                // Continuous air-water surface reflection on low-air water: subtle colourless Fresnel + narrow sun glint only.
                float3 surfSheen = float3(0.f);
                float clearW = (1.f-airS)*(1.f-airS)*smoothstep(.003f, .028f, sig*dL);
                if (layer==0 && clearW>1e-3f) {
                    float ndotv = saturate(abs(dot(-way, nStrand)));
                    float fres = .0204f+.9796f*pow(1.f-ndotv, 5.f);
                    float ambL = dot(baseAmb, float3(.299f, .587f, .114f));
                    float3 neutSky = mix(baseAmb, float3(ambL), .82f);
                    surfSheen = neutSky*(fres*.18f);
                    if (hasSun && sunVis>0.f) {
                        float3 hVec = normalize(src.direction-way);
                        float ndoth = saturate(dot(nStrand, hVec));
                        surfSheen += src.energy*(sunVis*.16f*pow(ndoth, 520.f));
                    }
                    surfSheen *= clearW;
                }
                float stepT = exp(-sig*dL);
                scatter += trans*((alb*inLight)*(1.f-stepT)+surfSheen+emit*dL);
                trans *= stepT;
            }
        }

        // Stage 3: far foot mist BEHIND the sheet center sCross (deterministic midpoints -> zero salt-and-pepper grain).
        if (hitMist && hitSheet && trans>.03f) {
            float r0 = max(m0, sCross), r1 = m1;
            if (r1>r0+1e-4f) {
                int rSteps = mirrored ? 2 : 4;
                float rDt = (r1-r0)/float(rSteps);
                for (int ms=0; ms<rSteps && trans>.03f; ++ms) {
                    float3 pm = eye+way*(r0+(float(ms)+.5f)*rDt);
                    float sigM = natFallsMistEval(pm, t, wind, rDt, v0, v1, v2, lRow, lipR, dropK, mBase, mRad, wBot, tBot, fwdB, latB);
                    if (sigM>1e-4f) {
                        float stepT = exp(-sigM*rDt);
                        scatter += trans*(v3.xyz*mistLit)*(1.f-stepT);
                        trans *= stepT;
                    }
                }
            }
        }
    }

    int grpStart = 0;
    while (grpStart<nPlumes && trans>.02f) {
        float start = pT0[grpStart], end = pT1[grpStart];
        bool fog = natRow(view, vStart+4*plumeIds[grpStart]+3).w<0.f;
        float4 fv0 = natRow(view, vStart+4*plumeIds[grpStart]);
        float4 fv1 = natRow(view, vStart+4*plumeIds[grpStart]+1);
        float minR = fv0.w, maxH = max(fv1.w, .2f);
        int grpEnd = grpStart+1;
        while (grpEnd<nPlumes && pT0[grpEnd]<=end) {
            end = max(end, pT1[grpEnd]);
            float4 ov0 = natRow(view, vStart+4*plumeIds[grpEnd]);
            float4 ov1 = natRow(view, vStart+4*plumeIds[grpEnd]+1);
            fog = fog || natRow(view, vStart+4*plumeIds[grpEnd]+3).w<0.f;
            minR = min(minR, ov0.w);
            maxH = max(maxH, ov1.w);
            ++grpEnd;
        }
        float cutoff = fog ? .02f : .035f;
        bool multiSub = view.shutter.w>2.f;
        int budget = mirrored ? 6 : (multiSub ? 14 : 20), used = 0;
        float seg1;
        for (float seg0=start; seg0<end && trans>cutoff; seg0=seg1) {
            // Only a plume needs its own interval. Overlapping banks share one march.
            seg1 = end;
            bool plume = !fog;
            if (fog && grpEnd>grpStart+1) for (int m=grpStart; m<grpEnd; ++m) {
                if (pT1[m]<=seg0 || natRow(view, vStart+4*plumeIds[m]+3).w<0.f) continue;
                if (pT0[m]>seg0) { seg1 = min(seg1,pT0[m]); break; }
                seg1 = min(seg1,pT1[m]);
                plume = true;
            }
            // Keep the shared budget, but never skip a whole interval between plumes.
            int through = fog ? int(float(budget)*(seg1-start)/(end-start)+.5f) : 0;
            int steps = max(1,through-used);
            used = through;
            float span = seg1-seg0;
            if (!fog && span<=1e-4f) continue;
            if (plume) {
                float screenPx = (maxH*camFy)/max(.5f*(seg0+seg1), 1.f);
                float sizeK = smoothstep(28.f, 520.f, screenPx);
                int minSteps = mirrored ? 6 : (multiSub ? int(mix(10.f, 20.f, sizeK)) : int(mix(14.f, 26.f, sizeK)));
                int maxSteps = mirrored ? 10 : (multiSub ? int(mix(16.f, 28.f, sizeK)) : int(mix(20.f, 38.f, sizeK)));
                float targetDt = max(.06f, mix(.34f, .15f, sizeK)*max(minR, .22f));
                steps = max(steps, clamp(int(ceil(span/targetDt)), minSteps, maxSteps));
            }
            float dt = span/float(steps);

            // Hoist slowly varying ambient sky and directional emitter once per segment instead of per step.
            float3 segMid = eye+way*(.5f*(seg0+seg1));
            float3 baseAmb = natAmbientLight(segMid, view);
#if ASHEN_GL
            CoreEmitter src = coreEmitter(segMid-view.cameraOrigin.xyz);
#else
            CoreEmitter src = coreEmitter(segMid, view);
#endif
            bool hasSun = max(src.energy.r, max(src.energy.g, src.energy.b))>1e-4f;

            // Coarse shadow and sky-occlusion cache: refresh every 3rd active density step (3x fewer shadow probes).
            float cachedSkyOcc = .75f, cachedVis = 1.f, cachedSunAtten = .7f;
            int litAge = 99;
            float4 sv0, sv1, sv2, sv3, slRow;
            bool singleVol = (grpEnd-grpStart)==1;
            if (singleVol) {
                int idx0 = plumeIds[grpStart];
                sv0 = natRow(view, vStart+4*idx0); sv1 = natRow(view, vStart+4*idx0+1);
                sv2 = natRow(view, vStart+4*idx0+2); sv3 = natRow(view, vStart+4*idx0+3);
                slRow = hasLedges ? natRow(view, ledgeBase+idx0) : float4(0.f);
            }

            for (int s=0; s<steps && trans>cutoff; ++s) {
                float cur = seg0+(float(s)+jitter)*dt;
                float3 point = eye+way*cur;
                float sigTot = 0.f; float3 light = float3(0.f);
                for (int m=grpStart; m<grpEnd; ++m) {
                    float3 p = point;
                    float width = dt, weight = 1.f;
                    if (!singleVol && fog) {
                        // Sample even a bank wholly inside one step, over just the part it fills.
                        float lo = seg0+float(s)*dt, hi = s+1==steps ? seg1 : seg0+float(s+1)*dt;
                        if (pT0[m]>=hi || pT1[m]<=lo) continue;
                        if (pT0[m]>lo || pT1[m]<hi) {
                            lo = max(lo,pT0[m]); hi = min(hi,pT1[m]);
                            p = eye+way*(.5f*(lo+hi));
                            width = hi-lo; weight = width/dt;
                        }
                    } else if (!singleVol && (cur<pT0[m] || cur>=pT1[m])) continue;
                    float4 v0, v1, v2, v3, lRow;
                    if (singleVol) { v0 = sv0; v1 = sv1; v2 = sv2; v3 = sv3; lRow = slRow; }
                    else {
                        int idx = plumeIds[m];
                        v0 = natRow(view, vStart+4*idx); v1 = natRow(view, vStart+4*idx+1);
                        v2 = natRow(view, vStart+4*idx+2); v3 = natRow(view, vStart+4*idx+3);
                        lRow = hasLedges ? natRow(view, ledgeBase+idx) : float4(0.f);
                    }
                    float3 emit, alb; float g, airS;
                    float sig = natVolumeField(p, t, wind, width, v0, v1, v2, v3, lRow, emit, alb, g, airS);
                    if (v3.w<0.f) {
                        if (sig<=1e-5f) continue;
                        sig *= weight;
                        float3 inLight = natAmbientLight(p, view)*.9f;
#if ASHEN_GL
                        CoreEmitter src = coreEmitter(p-view.cameraOrigin.xyz);
                        float vis = corePlainSun(p-view.cameraOrigin.xyz);
#else
                        CoreEmitter src = coreEmitter(p, view);
                        float vis = corePlainSun(p, view, shadow);
#endif
                        if (vis>0.f && max(src.energy.r, max(src.energy.g, src.energy.b))>1e-4f) {
                            float hg = .079577f*(1.f-g*g)/pow(max(1.f+g*g-2.f*g*dot(way, src.direction), 1e-3f), 1.5f);
                            inLight += src.energy*(vis*(1.15f*hg+.12f));
                        }
                        for (int li=0; li<min(nLamps, 4); ++li) {
                            CoreLamp L = view.lamps[li];
                            float3 q = .5f*(L.from.xyz+L.to.xyz), dl = q-p;
                            float d2 = max(dot(dl,dl), .05f); float3 ldir = dl*rsqrt(d2);
                            inLight += lampLight(L, ldir, d2)*(.5f+.9f*saturate(dot(way, ldir)*.5f+.5f));
                        }
                        sigTot += sig;
                        light += sig*(alb*inLight);
                        continue;
                    }
                    if (sig<=1e-4f && max(emit.r, max(emit.g, emit.b))<=1e-4f) continue;
                    light += emit;
                    if (sig>1e-4f) {
                        bool isWaterVol = airS<.99f;
                        float probe = isWaterVol ? max(.36f, 1.55f*v0.w) : max(.024f, .45f*v0.w);
                        float hFrac = saturate((p.z-v0.z)/max(v1.w, .2f));
                        float3 inLight = baseAmb*(.56f+.44f*hFrac);
                        bool refreshProbe = (!singleVol) || (litAge>=3);
                        if (refreshProbe) {
                            if (isWaterVol) {
                                float upTau = natVolDensityFast(p+float3(0.f,0.f,probe*.85f), t, wind, v0, v1, v2, v3)*(probe*.85f);
                                cachedSkyOcc = exp(-upTau*1.65f)*(.30f+.70f*trans);
                            }
                            if (hasSun) {
#if ASHEN_GL
                                cachedVis = corePlainSun(p-view.cameraOrigin.xyz);
#else
                                cachedVis = corePlainSun(p, view, shadow);
#endif
                                if (cachedVis>0.f) {
                                    float tau = natVolDensityFast(p+src.direction*probe, t, wind, v0, v1, v2, v3)*probe;
                                    cachedSunAtten = isWaterVol ? (exp(-tau*2.05f)+.18f*alb.b*exp(-tau*.45f))
                                                                : (exp(-tau*.90f)+.30f*alb.g*exp(-tau*.23f));
                                } else {
                                    cachedSunAtten = 0.f;
                                }
                            }
                            if (singleVol) litAge = 0;
                        } else {
                            ++litAge;
                        }
                        if (isWaterVol) {
                            inLight *= mix(.16f, .88f, cachedSkyOcc);
                            if (airS<.65f) {
                                float glint = (1.f-airS)*(.25f+.75f*pow(saturate(1.f-abs(way.z)), 2.6f));
                                inLight += baseAmb*(.85f*glint);
                            }
                        }
                        if (hasSun && cachedVis>0.f) {
                            float hg = .079577f*(1.f-g*g)/pow(max(1.f+g*g-2.f*g*dot(way, src.direction), 1e-3f), 1.5f);
                            float specW = isWaterVol && airS<.65f ? (1.f-airS)*.55f*pow(saturate(dot(way, src.direction)*.5f+.5f), 10.f) : 0.f;
                            inLight += src.energy*(cachedVis*(1.45f*hg+.09f+specW))*cachedSunAtten;
                        }
                        if (v2.y>0.f) {
                            float sootW = clamp(fract(v2.w), 0.f, 1.f);
                            float oily = smoothstep(.46f, .96f, sootW);
                            // Cool night-sky/moonlight fill on grey woodsmoke so it stays neutral grey right above the flame, never tan.
                            inLight += float3(.024f, .028f, .036f)*(1.f-oily)*smoothstep(.10f, .34f, hFrac);
                            float3 fsrc = v0.xyz+normalize(v1.xyz+float3(1e-5f))*(.11f*v1.w), df = p-fsrc;
                            float d2f = dot(df, df);
                            float falloff = mix(18.f, 3.2f, oily);
                            float fireGlow = mix(.08f, 16.f, oily);
                            float selfTau = oily>.2f ? natVolDensityFast(p-normalize(df+float3(1e-5f))*probe, t, wind, v0, v1, v2, v3)*probe : sig*probe*.6f;
                            float curlShade = .36f+.82f*exp(-sig*v0.w*.68f);
                            inLight += float3(1.f,.56f,.20f)*(v2.y*v2.y*fireGlow*v0.w*v0.w/(d2f*falloff+.45f*v0.w*v0.w))*(exp(-selfTau*1.05f)+.22f*exp(-selfTau*.30f))*curlShade;
                        }
                        if (nLamps>0) {
                            // Keep woodsmoke above a campfire cool grey by tapering warm fire-lamp spill right at the flame tips.
                            float woodLampFade = (v2.y>0.f && fract(v2.w)<.55f) ? (1.f-.92f*smoothstep(.07f, .28f, hFrac)) : 1.f;
                            int evals = woodLampFade>.04f ? min(nLamps, 4) : 0;
                            for (int li=0; li<evals; ++li) {
                                CoreLamp L = view.lamps[li];
                                float far2;
                                float3 q = lampPoint(L, p, .5f, .5f, far2);
                                float3 dl = q-p; float d2 = max(dot(dl,dl), .04f); float3 ldir = dl*rsqrt(d2);
                                float3 le = lampLight(L, ldir, max(far2, .04f));
                                if (max(le.r, max(le.g, le.b))>.003f) {
                                    float hgL = .079577f*(1.f-g*g)/pow(max(1.f+g*g-2.f*g*dot(way, ldir), 1e-3f), 1.5f);
                                    inLight += le*((1.45f*hgL+.08f)*woodLampFade)*exp(-sig*probe*.45f);
                                }
                            }
                        }
                        sigTot += sig;
                        light += sig*(alb*inLight);
                    }
                }
                float tau = sigTot*dt, stepT = exp(-tau);
                float litLength = tau>.001f ? (1.f-stepT)/sigTot : dt;
                scatter += trans*light*litLength;
                trans *= stepT;
            }
        }
        grpStart = grpEnd;
    }
}

// Reflect GPU volumes (waterfalls via exact analytic sheet crossing with real strands & gaps; fire/smoke via fast march).
WHOLE inline void naturePlanarReflect(float3 from, float3 dir, float2 pixel, float turn, constant CoreView &view, thread float3 &reflected) {
    float4 hdr = natRow(view, 0);
    int vStart = 8+int(hdr.y+.5f), count = min(int(hdr.z+.5f), 16);
    if (count<=0 || dir.z<=-.02f) return;
    float t = view.zenithAndTime.w;
    float2 wind = view.climate.xy;
    float vTrans = 1.f; float3 vScat = float3(0.f);
    float dice = natNoise(pixel, turn, view.shutter.w);
    float3 sunE = view.sunlightAndAmbient.xyz*view.directionAndPower.w;
    float3 amb = view.sunlightAndAmbient.w*mix(pow(max(view.horizonAndFog.xyz, float3(0.f)), float3(2.2f))*.48f+.14f, float3(.72f, .84f, 1.04f), .5f);
    int hdrFlags = int(hdr.w+.5f);
    int ledgeBase = vStart+4*count+((hdrFlags&1)!=0 ? 256 : 0);
    bool hasLedges = (hdrFlags&2)!=0;
    float camFy = length(float3(view.camera[0][1], view.camera[1][1], view.camera[2][1]))*.5f*max(view.viewportAndFlags.y, 360.f);
    for (int i=0; i<count && vTrans>.06f; ++i) {
        float4 v0 = natRow(view, vStart+4*i), v1 = natRow(view, vStart+4*i+1), v2 = natRow(view, vStart+4*i+2), v3 = natRow(view, vStart+4*i+3);
        float t0, t1;
        if (v3.w<0.f || !natVolumeHit(from, dir, 2500.f, wind, v0, v1, v2, v3, t0, t1)) continue;
        float bits = floor(v3.w+5e-4f);
        float tmp2 = floor(bits/1024.f);
        float lipR = 1.f+15.f*((tmp2-64.f*floor(tmp2/64.f))/63.f);
        float dropK = floor(tmp2/64.f)/63.f;
        if (dropK>.01f) {
            float4 lRow = hasLedges ? natRow(view, ledgeBase+i) : float4(0.f);
            float sCross, sHalf; float2 fwd2; float3 nSheet;
            if (natFallsCross(from, dir, t0, t1, v0, v1, v2, wind, lRow, lipR, dropK, sCross, sHalf, fwd2, nSheet)) {
                float3 pC = from+dir*sCross;
                float pixFoot = (length(view.eyeAndPlane.xyz-from)+sCross)/max(camFy, 180.f);
                float3 emit, alb, nStrand; float g, airS, grooveAO, selfSun;
                float sideSign = dot(dir.xy, fwd2)<0.f ? 1.f : -1.f;
                float3 sunDir = normalize(view.directionAndPower.xyz+float3(0.f, 0.f, 1e-5f));
                float sig = natFallsSheetEval(pC, t, wind, pixFoot, v0, v1, v2, v3, lRow, lipR, dropK, sideSign, nSheet, sunDir,
                                              emit, alb, g, airS, nStrand, grooveAO, selfSun);
                if (sig>1e-4f || max(emit.r, max(emit.g, emit.b))>1e-4f) {
                    float dPath = 1.85f*sHalf;
                    float stepT = exp(-sig*dPath);
                    float sunWrap = saturate((dot(nStrand, sunDir)+.22f)/1.22f);
                    float3 lit = amb*(.58f*grooveAO)+sunE*(selfSun*(.16f*sunWrap+.22f*pow(saturate(dot(nStrand, sunDir)), 2.2f)));
                    vScat += vTrans*((alb*lit)*(1.f-stepT)+emit*dPath);
                    vTrans *= stepT;
                }
            }
            continue;
        }
        float dt = (t1-t0)*(1.f/6.f);
        for (int k=0; k<6 && vTrans>.06f; ++k) {
            float3 p = from+dir*(t0+(float(k)+dice)*dt);
            float sig = natVolDensityFast(p, t, wind, v0, v1, v2, v3);
            if (sig>1e-4f) {
                float stepT = exp(-sig*dt);
                float3 emit = float3(0.f);
                if (v2.y>0.f) {
                    float u = clamp((p.z-v0.z)/max(v1.w,.2f), 0.f, 1.f);
                    emit = float3(1.8f, .62f, .09f)*(v2.y*(1.f-smoothstep(.08f, .50f, u))*2.4f);
                }
                vScat += vTrans*(v3.xyz*(amb*.85f+sunE*.18f)+emit)*(1.f-stepT);
                vTrans *= stepT;
            }
        }
    }
    if (vTrans<.999f || max(vScat.r, max(vScat.g, vScat.b))>1e-5f) {
#if ASHEN_LINEAR
        reflected = reflected*vTrans+vScat;
#else
        float3 lin = -log(max(float3(1.f)-pow(min(reflected, float3(.9999f)), float3(2.2f)), float3(1e-4f)));
        lin = lin*vTrans+vScat;
        reflected = pow(float3(1.f)-exp(-max(lin, float3(0.f))), float3(1.f/2.2f));
#endif
    }
}

#if !ASHEN_GL && ASHEN_RT
WHOLE inline void natureReflect(float3 from, float3 dir, float dist, float dice, constant CoreView &view,
                          CoreShadow shadow, CoreWorld sceneAS, const device CoreObject *mesh, thread float3 &endLight) {
    float4 hdr = natRow(view, 0);
    int vStart = 8+int(hdr.y+.5f), count = min(int(hdr.z+.5f), 16);
    if (count<=0) return;
    float t = view.zenithAndTime.w, cap = min(dist, 2500.f);
    float2 wind = view.climate.xy;
    float vTrans = 1.f; float3 vScat = float3(0.f);
    float3 sunE = view.sunlightAndAmbient.xyz*view.directionAndPower.w;
    for (int i=0; i<count && vTrans>.04f; ++i) {
        float4 v0 = natRow(view, vStart+4*i), v1 = natRow(view, vStart+4*i+1), v2 = natRow(view, vStart+4*i+2), v3 = natRow(view, vStart+4*i+3);
        float t0, t1;
        if (v3.w<0.f || !natVolumeHit(from, dir, cap, wind, v0, v1, v2, v3, t0, t1)) continue;
        float3 amb = natAmbientLight(from+dir*(.5f*(t0+t1)), view);
        float bits = floor(v3.w+5e-4f);
        float dropK = floor(floor(bits/1024.f)/64.f)/63.f;
        float dt = (t1-t0)*(1.f/8.f);
        for (int k=0; k<8 && vTrans>.04f; ++k) {
            float3 p = from+dir*(t0+(float(k)+dice)*dt);
            float sig = natVolDensityFast(p, t, wind, v0, v1, v2, v3);
            if (sig>1e-4f) {
                float stepT = exp(-sig*dt);
                float3 emit = float3(0.f);
                if (v2.y>0.f) {
                    float u = clamp((p.z-v0.z)/max(v1.w,.2f), 0.f, 1.f);
                    emit = float3(1.8f, .62f, .09f)*(v2.y*(1.f-smoothstep(.08f, .55f, u))*2.4f);
                }
                float3 lit = amb*(dropK>.01f ? .72f : .85f)+sunE*(dropK>.01f ? .28f : .18f);
                float3 col = dropK>.01f ? mix(float3(.34f, .46f, .56f), v3.xyz, smoothstep(.2f, 1.6f, sig)) : v3.xyz;
                vScat += vTrans*(col*lit+emit)*(1.f-stepT);
                vTrans *= stepT;
            }
        }
    }
    endLight = endLight*vTrans+vScat;
}
#endif
// END NATURE_VOLS

// BEGIN NATURE_WEATHER
// 3D depth-occluded rain, snow and custom particles: variable Marshall-Palmer streak lengths and
// brightness, inverse-square lamp flashing via engine light calls, and distance fade without a second rain haze.
WHOLE inline void natWeatherMarch(float3 eye, float3 way, float away, float2 pixel, float turn, bool mirrored,
                            constant CoreView &view
#if !ASHEN_GL
                            , CoreShadow shadow
#if ASHEN_RT
                            , CoreWorld sceneAS, const device CoreObject *mesh
#endif
#endif
                            , thread float3 &scatter, thread float &trans) {
    if (mirrored) return;
    float4 pr0 = natRow(view, 4), pr1 = natRow(view, 5), pr2 = natRow(view, 6);
    float amt = pr0.x;
    if (amt<=.001f) return;
    float rBase = max(pr0.y, .0003f), streak = max(pr0.z, 0.f), flutter = max(pr0.w, 0.f);
    float streakK = saturate(streak);
    float3 baseVel = pr1.xyz, tint = pr2.rgb;
    float glow = max(pr1.w, 0.f), seed = floor(pr2.w+5e-4f), t = view.zenithAndTime.w;
    float2 wind = view.climate.xy;
    float pixAng = 2.f/(max(length(float3(view.camera[0][1], view.camera[1][1], view.camera[2][1])), .5f)*max(view.viewportAndFlags.y, 360.f));
    int nLamps = int(view.room.x);
    float3 skyAmb = natAmbientLight(eye+way*6.f, view);

    float4 hdrW = natRow(view, 0);
    int vStartW = 8+int(hdrW.y+.5f), nVolsW = min(int(hdrW.z+.5f), 16);
    // Hoist nearest/strongest fire volume once outside the DDA loop so rain catches warm fire glint cleanly.
    float4 fireV0 = float4(0.f); float fireHeat = 0.f;
    for (int vi=0; vi<nVolsW; ++vi) {
        float4 fv0 = natRow(view, vStartW+4*vi), fv2 = natRow(view, vStartW+4*vi+2);
        if (fv2.y>fireHeat) { fireHeat = fv2.y; fireV0 = fv0; }
    }
    int nSub = max(1, int(view.shutter.w+.5f)), curSub = int(view.shutter.z+.5f);
    // Only samples inside one exposure share the drops. A remembered look is a whole frame.
    bool stratStreak = streakK>.25f && nSub>1;
#if !ASHEN_GL
    if (view.adaptation.z>0.f) stratStreak = false;
#endif
    float subGain = stratStreak ? float(nSub) : 1.f;
    // Four distance bands to 62 m: keeps 1080p60 storm fast while rain fades smoothly into the base rain fog.
    float prob = saturate((.44f+.22f*streakK)*min(amt, 2.2f));
    float3 sw = float3(abs(way.x)<1e-6f ? (way.x<0.f ? -1e-6f : 1e-6f) : way.x,
                       abs(way.y)<1e-6f ? (way.y<0.f ? -1e-6f : 1e-6f) : way.y,
                       abs(way.z)<1e-6f ? (way.z<0.f ? -1e-6f : 1e-6f) : way.z);
    float3 invWay = 1.f/sw;
    int3 stepDir = int3(way.x>=0.f ? 1 : -1, way.y>=0.f ? 1 : -1, way.z>=0.f ? 1 : -1);

    for (int lvl=0; lvl<4 && trans>.03f; ++lvl) {
        float s0 = natRainNear[lvl], s1 = min(natRainFar[lvl], away);
        if (s1<=s0) continue;
        float cs = natRainCell[lvl]*(1.f-.14f*streakK);
        float3 cs3 = float3(cs, cs, cs*(1.f+2.4f*streakK));
        float3 vel = float3(baseVel.xy+wind*(.82f+.33f*streakK), baseVel.z*(1.f+.10f*float(lvl)));
        float speed = max(length(vel), .05f);
        float3 uVel = vel/speed;
        float3 off = float3(13.7f*float(lvl)+seed*3.1f, 29.3f*float(lvl)+seed*5.7f, 7.9f*float(lvl));
        float3 gStart = (eye+way*s0-vel*t+off)/cs3, tDelta = abs(cs3*invWay);
        int3 cell = int3(floor(gStart));
        float3 bOff = float3(way.x>=0.f ? 1.f : 0.f, way.y>=0.f ? 1.f : 0.f, way.z>=0.f ? 1.f : 0.f);
        float3 nextB = (float3(cell)+bOff)*cs3-(eye-vel*t+off);
        float3 tMax = s0+max((nextB-way*s0)*invWay, float3(0.f));
        float sCur = s0;

        for (int step=0; step<7 && sCur<s1 && trans>.03f; ++step) {
            float sNext = min(min(tMax.x, min(tMax.y, tMax.z)), s1);
            float3 cf = float3(cell);
            float h0 = studioHash(cf+float3(seed, float(lvl)*19.f, 3.7f));
            if (h0<prob) {
                float h3 = studioHash(cf+float3(37.7f,23.9f,11.1f));
                // Stratified subframe ownership: each raindrop draws ONE continuous soft streak over the whole exposure,
                // eliminating parallel multi-subframe ghost bundles during camera motion.
                int owner = min(nSub-1, int(floor(h3*float(nSub))));
                if (!stratStreak || owner==curSub) {
                float h1 = studioHash(cf+float3(7.1f,13.3f,29.7f));
                float h2 = studioHash(cf+float3(19.9f,3.1f,41.3f));
                float h4 = studioHash(cf+float3(53.1f,11.7f,23.3f));
                float3 cLoc = float3(.20f+.60f*h1, .20f+.60f*h2, .24f+.52f*h3);
                if (flutter>1e-4f) {
                    float ph = 6.283185f*h0+2.1f*t;
                    cLoc = clamp(cLoc+flutter*float3(sin(ph), cos(ph*.87f+1.3f), .28f*sin(ph*1.4f)), float3(.08f), float3(.92f));
                }
                float3 cWorld = (cf+cLoc)*cs3+vel*t-off;
                float sHit0 = dot(cWorld-eye, way);
                // Per-drop size distribution drives both physical radius and streak length; enforce >=1.45px soft width to kill pixel dashing.
                float sizeVar = .38f+1.45f*h4*h4;
                float rPhys = rBase*sizeVar*(1.f+.42f*float(lvl));
                float rPix = max(sHit0*pixAng*mix(.92f, 1.48f, streakK), .0008f);
                float rBokeh = (1.f-.88f*streakK)*(sHit0<1.45f ? .015f*saturate((1.45f-sHit0)/1.05f) : 0.f);
                float rEff = max(max(rPhys, rPix), rBokeh);
                float lenVar = .26f+1.55f*h1*h1;
                float hL = rBokeh>rPhys*1.2f ? 0.f : min(.24f*cs3.z, streak*(.072f+.012f*speed)*lenVar*(1.f+.22f*float(lvl)));
                float3 w0 = eye-cWorld;
                float b = dot(way, uVel);
                float uSeg = hL>1e-4f ? clamp((dot(w0,uVel)-b*dot(w0,way))/max(1e-5f, 1.f-b*b), -hL, hL) : 0.f;
                float3 pDrop = cWorld+uVel*uSeg, rel = pDrop-eye;
                float sHit = dot(rel, way);
                float3 miss = rel-way*sHit;
                float alongV = dot(miss, uVel);
                float dPerp = (hL>.02f || rBokeh>rPhys) ? length(miss) : sqrt(max(0.f, dot(miss,miss)-.45f*alongV*alongV));
                float alpha = 0.f;
                if (sHit>.36f && sHit<away && dPerp<rEff) {
                    // Smooth cosine longitudinal taper + C2 bell-curve cross-section (never checkerboard dashed).
                    float uEnd = hL>.01f ? saturate(abs(uSeg)/hL) : 0.f;
                    float endTaper = hL>.01f ? cos(1.570796f*uEnd)*(.74f+.26f*smoothstep(-hL, hL*.4f, uSeg)) : 1.f;
                    float nearFade = smoothstep(.36f+18.f*rBase, .82f+42.f*rBase, sHit);
                    float area2D = min(.92f, 1.35f*saturate((rPhys*rPhys)/max(rEff*rEff, 1e-8f)))*nearFade;
                    float line1D = (.36f+.54f*sizeVar)*saturate(rPhys/rEff)*smoothstep(.38f, 1.6f, sHit);
                    float uR = dPerp/max(rEff, 1e-6f);
                    float prof = (rBokeh>rPhys) ? (.35f+.65f*smoothstep(rEff, rEff*.45f, dPerp))*smoothstep(rEff, rEff*.72f, dPerp)
                                                : pow(saturate(1.f-uR*uR), mix(1.25f, 1.85f, streakK));
                    // Rain streaks fade with distance into atmospheric haze; snow keeps visibility further out.
                    float distFade = mix(1.f/(1.f+.018f*sHit), exp(-sHit*.040f)/(1.f+.058f*sHit), streakK);
                    alpha = mix(area2D, line1D, streakK)*prof*endTaper*distFade;
                }
                if (alpha>.002f) {
                    float3 wHit = eye+way*sHit;
                    float shelter = 1.f;
#if !ASHEN_GL && ASHEN_RT
                    if (sHit<9.f && wHit.z<7.f && alpha>.03f) {
                        float reachS = uVel.z<-.05f ? 12.f : min(9.f, max(0.f, wHit.z-.08f));
                        if (reachS>.12f) {
                            float3 roofVis = emitterRay(wHit, wHit-uVel*reachS, sceneAS, mesh);
                            shelter = max(roofVis.r, max(roofVis.g, roofVis.b));
                        }
                    }
#endif
                    if (shelter>.05f) {
                        float bandFade = smoothstep(s0*.85f, s0*1.18f, sHit)*(lvl==3 ? (1.f-smoothstep(48.f, 66.f, sHit)) : (1.f-smoothstep(natRainFar[lvl]*.76f, natRainFar[lvl], sHit)));
                        alpha *= shelter*bandFade;
                        if (alpha>.0018f) {
                            // Keep faint silvery sky rim scatter on rain even between lightning flashes at dusk/night.
                            float3 skyRim = max(skyAmb, float3(.062f, .080f, .118f)*(.55f+.45f*saturate(way.z+.35f)));
                            float3 pLight = mix(skyAmb*.92f, skyRim*.74f, streakK)+glow*2.2f;
#if ASHEN_GL
                            CoreEmitter src = coreEmitter(wHit-view.cameraOrigin.xyz);
#else
                            CoreEmitter src = coreEmitter(wHit, view);
#endif
                            if (max(src.energy.r, max(src.energy.g, src.energy.b))>1e-4f) {
#if ASHEN_GL
                                float vis = corePlainSun(wHit-view.cameraOrigin.xyz);
#else
                                float vis = corePlainSun(wHit, view, shadow);
#endif
                                float cSun = dot(way, src.direction);
                                float phase = mix(.52f+.58f*pow(saturate(cSun*.5f+.5f), 2.5f),
                                                  .20f+1.65f*pow(saturate(cSun*.5f+.5f), 5.f), streakK);
                                pLight += src.energy*(vis*phase);
                            }
                            for (int li=0; li<min(nLamps, 4); ++li) {
                                CoreLamp L = view.lamps[li];
                                float far2;
                                float3 q = lampPoint(L, wHit, .5f, .5f, far2);
                                float3 dl = q-wHit; float d2 = max(dot(dl,dl), .04f);
                                float3 ldir = dl*rsqrt(d2);
                                float3 le = lampLight(L, ldir, max(far2, .04f));
                                // Glint brightening as rain drops pass through a lamp's near field.
                                float nearBoost = mix(1.f, 1.f+2.8f*exp(-d2*.07f), streakK);
                                float lPh = mix(.65f, .38f+2.2f*pow(saturate(dot(way, -ldir)*.5f+.5f), 4.5f), streakK);
                                pLight += le*(lPh*nearBoost);
                            }
                            // Catch warm amber glint on rain falling in front of a fire volume.
                            if (fireHeat>.1f) {
                                float3 df = fireV0.xyz-wHit; float d2f = max(dot(df,df), .18f);
                                pLight += float3(1.f,.44f,.12f)*(fireHeat*2.8f*fireV0.w/(d2f*.35f+1.f));
                            }
                            float brightVar = mix(.82f+.36f*h2, .52f+1.10f*h2*h2, streakK);
                            scatter += trans*(alpha*subGain)*(tint*pLight*brightVar);
                            trans *= (1.f-min(.92f, alpha*subGain)*mix(.74f, .28f, streakK));
                        }
                    }
                }
                }
            }
            sCur = sNext;
            if (tMax.x<=tMax.y && tMax.x<=tMax.z) { tMax.x += tDelta.x; cell.x += stepDir.x; }
            else if (tMax.y<=tMax.z) { tMax.y += tDelta.y; cell.y += stepDir.y; }
            else { tMax.z += tDelta.z; cell.z += stepDir.z; }
        }
    }
}

WHOLE inline void natureAir(float3 eye, float3 way, float away, float2 pixel, float turn, constant CoreView &view
#if !ASHEN_GL
                      , CoreShadow shadow
#if ASHEN_RT
                      , CoreWorld sceneAS, const device CoreObject *mesh
#endif
#endif
                      , thread float3 &rgb) {
    float3 scatter = float3(0.f); float trans = 1.f;
#if ASHEN_GL
    natVolumesMarch(eye, way, away, pixel, turn, false, view, scatter, trans);
    natWeatherMarch(eye, way, away, pixel, turn, false, view, scatter, trans);
#else
#if ASHEN_RT
    natVolumesMarch(eye, way, away, pixel, turn, false, view, shadow, sceneAS, mesh, scatter, trans);
    natWeatherMarch(eye, way, away, pixel, turn, false, view, shadow, sceneAS, mesh, scatter, trans);
#else
    natVolumesMarch(eye, way, away, pixel, turn, false, view, shadow, scatter, trans);
    natWeatherMarch(eye, way, away, pixel, turn, false, view, shadow, scatter, trans);
#endif
#endif
    if (trans<.9999f || max(scatter.r, max(scatter.g, scatter.b))>1e-5f) {
#if ASHEN_LINEAR
        rgb = rgb*trans+scatter;
#else
        float3 lin = -log(max(float3(1.f)-pow(min(rgb, float3(.9999f)), float3(2.2f)), float3(1e-4f)));
        lin = lin*trans+scatter;
        rgb = pow(float3(1.f)-exp(-max(lin, float3(0.f))), float3(1.f/2.2f));
#endif
    }
}

#if !ASHEN_GL
template<typename DepthTex>
inline float3 natureAirPass(DepthTex depth, uint2 at, float2 ndc, float3 eye, constant CoreView &view, CoreShadow shadow
#if ASHEN_RT
                          , CoreWorld sceneAS, const device CoreObject *mesh
#endif
                          , float3 rgb) {
#if ASHEN_MANY
    float zN = depth.read(at, uint(view.shutter.z)%depth.get_num_samples());
#else
    float zN = depth.read(at);
#endif
    float4 eN = view.inverseCamera*float4(ndc, view.room.w>0 ? zN : zN*2.f-1.f, 1.f);
    float3 wN = eN.xyz/eN.w-eye; float dN = length(wN); wN /= max(dN, 1e-6f);
    if (view.room.w>0 ? zN<=0.f : zN>=1.f) dN = 1e4f;
    natureAir(eye, wN, dN, float2(at), view.shutter.z, view, shadow
#if ASHEN_RT
              , sceneAS, mesh
#endif
              , rgb);
    return rgb;
}
#endif
// END NATURE_WEATHER

// BEGIN NATURE_SURF
// Analytical gradient for smooth raindrop impact rings on water and puddles (zero 2x2 quad stair-stepping).
inline float2 natRainRingsGrad(float2 xy, float t, float foot, float amount) {
    if (foot>.24f) return float2(0.f);
    float filt = (1.f-smoothstep(.04f, .22f, foot))*min(1.4f, amount);
    float2 gSum = float2(0.f);
    float sc = 2.65f, rate = 1.62f;
    float2 g = xy*sc+17.3f, baseC = floor(g), fg = fract(g);
    int2 qOff = int2(fg.x>=.5f ? 0 : -1, fg.y>=.5f ? 0 : -1);
    for (int j=0; j<=1; ++j) for (int i=0; i<=1; ++i) {
        float2 cell = baseC+float2(float(qOff.x+i), float(qOff.y+j));
        float h0 = studioHash(float3(cell, 3.1f));
        if (h0>.68f*saturate(amount)) continue;
        float2 ctr = cell+.22f+.56f*float2(studioHash(float3(cell,5.7f)), studioHash(float3(cell,9.3f)));
        float2 dxy = (g-ctr)/sc;
        float r = length(dxy), life = fract(t*rate+h0*7.13f)/rate, front = .72f*life;
        if (r>1e-4f && r<front+.07f && r<.46f) {
            float env = exp(-life*3.5f)*exp(-pow((r-front*.86f)/(.038f+.08f*life),2.f))*smoothstep(front+.045f, front-.025f, r);
            float dhdr = env*cos(64.f*(r-front))*64.f*.0032f - r*exp(-r*r/.0005f)*exp(-life*16.f)*16.8f;
            gSum += (dxy/r)*dhdr;
        }
    }
    return gSum*filt;
}

// Analytical surface gradient of wet-glass rivulets, daughter beads and contact-angle droplets:
// C1-continuous per-pixel normals so bright lamps refracted behind wet glass never stair-step in 2x2 blocks.
inline float3 natWetGlassNormal(float3 n, float3 p, float t, float foot, float rainWet) {
    float3 gVec = float3(0.f, 0.f, -1.f)-n*(-n.z);
    float3 downG = dot(gVec, gVec)>1e-4f ? normalize(gVec) : brushAxis(n);
    float3 sideG = cross(n, downG);
    float uG = dot(p, sideG), yG = dot(p, downG);
    float2 gradG = float2(0.f);
    float wiped = 0.f;
    float fadeR = 1.f-smoothstep(.02f, .16f, foot*8.f);

    if (fadeR>.005f) {
        for (int rk=0; rk<2; ++rk) {
            float pitch = rk==0 ? .17f : .095f;
            float col = floor(uG/pitch+float(rk)*11.3f);
            float hR = studioHash(float3(col, float(rk), 17.1f));
            if (hR<.68f*saturate(rainWet)) {
                // Smooth sin-sum meander so dzig/dy is analytical too.
                float y1 = yG*5.4f+hR*13.f, y2 = yG*13.2f+hR*29.f;
                float zig = .14f*pitch*(sin(y1)+.42f*sin(y2+1.7f));
                float dzigDy = .14f*pitch*(5.4f*cos(y1)+.42f*13.2f*cos(y2+1.7f));
                float du = (fract(uG/pitch+float(rk)*11.3f)-.5f)*pitch-zig;
                float spd = (.26f+.34f*hR)*(.6f+.4f*saturate(1.f-abs(n.z)));
                float cyc = .48f+.26f*hR;
                float yTravel = spd*t+.028f*sin(6.8f*t+hR*19.f)+hR*3.7f;
                float above = fract((yTravel-yG)/cyc)*cyc; // increases as yG decreases (d(above)/dyG = -1)
                float dy = above-.018f;
                float sy = dy>0.f ? .55f : 1.35f;
                float rad = .0072f, invR2 = 1.f/(rad*rad);
                float q2 = (du*du+(dy*sy)*(dy*sy))*invR2;
                if (q2<1.f) {
                    float dHdq = -2.2f*pow(1.f-q2, 1.2f)*.0034f*fadeR;
                    float ddu = 2.f*du*invR2;
                    float ddy = 2.f*dy*sy*sy*invR2*(-1.f) - ddu*dzigDy;
                    gradG += float2(dHdq*ddu, dHdq*ddy);
                }
                // Smooth sinusoidal daughter beads along the wake above the teardrop.
                float beadChain = .5f+.5f*sin(yG*115.f+col*7.3f);
                float wTrail = .0038f*(.65f+.48f*beadChain);
                float qT = (du*du)/(wTrail*wTrail);
                float wakeEnv = smoothstep(.82f*cyc, .02f, above)*smoothstep(.004f, .028f, above);
                if (qT<1.f && wakeEnv>.005f) {
                    float hAmp = .00095f*wakeEnv*(.38f+.62f*beadChain)*fadeR;
                    float dhdu = hAmp*(-2.0f*pow(1.f-qT, 1.0f))*(2.f*du/(wTrail*wTrail));
                    float dhdy = -dhdu*dzigDy + (.00095f*wakeEnv*fadeR*.62f*.5f*115.f*cos(yG*115.f+col*7.3f))*pow(1.f-qT, 2.0f)*.12f;
                    gradG += float2(dhdu, dhdy);
                }
                wiped = max(wiped, exp(-pow(du/.009f, 2.f))*smoothstep(.75f*cyc, .01f, above));
            }
        }
    }

    // Contact-angle droplets with C2-smooth domes (slope -> 0 at rim) and smooth lens scale:
    // eliminates square-crumb lamp breakup while keeping glossy round refracting raindrops.
    for (int dk=0; dk<3; ++dk) {
        float sc = natDropSize[dk];
        float fadeD = 1.f-smoothstep(.0020f, .011f, foot*sc*.24f);
        if (fadeD<=.005f) continue;
        float2 guv = float2(uG, yG)*sc+float(dk)*19.7f, dc = floor(guv);
        float hd = studioHash(float3(dc, 41.f+float(dk)*13.f));
        if (hd<(.50f+.08f*float(dk))*saturate(rainWet)*(1.f-.85f*wiped)) {
            float2 ctr = .24f+.52f*float2(studioHash(float3(dc,3.7f)), studioHash(float3(dc,8.9f)));
            float2 d = fract(guv)-ctr;
            float sy = d.y>0.f ? 1.15f : .84f;
            float rad = .20f+.15f*hd, invR2 = 1.f/(rad*rad);
            float r2 = (d.x*d.x+(d.y*sy)*(d.y*sy))*invR2;
            if (r2<1.f) {
                float amp = (.0034f/sc)*(dk==2 ? .42f : 1.f)*fadeD;
                float dH = -2.35f*pow(1.f-r2, 1.35f)*amp;
                gradG += float2(dH*(2.f*d.x*invR2*sc), dH*(2.f*d.y*sy*sy*invR2*sc));
            }
        }
    }
    if (dot(gradG, gradG)>1e-10f) return normalize(n-gradG.x*sideG-gradG.y*downG);
    return n;
}

// A town takes nearly all the room the compiler has, so the weather on it shares one noise. On people and on a material of
// many pieces that sharing is what stops it. When a chip sees that otherwise, Core.mm asks again the other way round.
#if !ASHEN_GL && ASHEN_CITY == !(ASHEN_WAY & 4)
__attribute__((noinline)) static float natGrain(float3 p) { return coreGrain(p); }
#else
#define natGrain coreGrain
#endif

#if !ASHEN_GL && ASHEN_RT && !ASHEN_MATTER
// Where snow comes to lie, which rays tell. For people and towns they stand in a function of their own, or the weather
// on them is more than Apple's compiler can build.
#if ASHEN_FOLK || ASHEN_CITY
#define NAT_APART __attribute__((noinline))
#else
#define NAT_APART WHOLE
#endif
struct NatLie { float shelter, corner, ledgeBank; float3 driftPush; };
NAT_APART static NatLie natLie(float3 p, float3 ground, float3 n, float2 wWind, float driftN, float snowCover,
                                    CoreWorld sceneAS, const device CoreObject *mesh) {
    float shelter = 1.f, corner = 0.f, ledgeBank = 0.f;
    float3 driftPush = 0.f;
    float2 swirl = (float2(driftN, natGrain(p*1.8f+17.f))-.5f)*.52f;
    float2 wTilt = float2(-.22f*wWind.x, -.22f*wWind.y);
    float3 upA = normalize(float3(wTilt.x+.42f+swirl.x, wTilt.y+.24f+swirl.y, 1.f));
    float3 sVisA = emitterRay(ground+n*.015f, ground+n*.015f+upA*18.f, sceneAS, mesh);
    float3 upB = normalize(float3(wTilt.x-.38f-swirl.y, wTilt.y-.32f+swirl.x, 1.f));
    float3 sVisB = emitterRay(ground+n*.015f, ground+n*.015f+upB*18.f, sceneAS, mesh);
    shelter = .52f*max(sVisA.r, max(sVisA.g, sVisA.b))+.48f*max(sVisB.r, max(sVisB.g, sVisB.b));
    if (n.z>.28f) {
        float2 wDir = length(wWind)>.05f ? normalize(wWind) : float2(.8f,.2f);
        for (int c=0; c<4; ++c) {
            // Worked out, not looked up: a list on the stack is an address, which stops Apple's compiler here.
            const float side = c%2 ? -1.f : 1.f;
            const float2 along = c < 2 ? float2(side,0.f) : float2(0.f,side);
            ray cr; cr.origin = ground+n*.015f+float3(0.f,0.f,.05f);
            cr.direction = float3(along, .05f); cr.min_distance = .008f; cr.max_distance = .82f;
            auto ch = coreMeet(cr, sceneAS);
            if (ch.type!=intersection_type::none && coreOptics(mesh[ch.geometry_id].albedo.w).x<.1f) {
                float nearK = 1.f-ch.distance/.82f;
                corner += nearK*nearK*(.78f+.42f*dot(along, wDir));
                driftPush -= float3(along, 0.f)*(nearK*.38f);
            }
        }
        corner = min(corner, 1.6f);
    } else if (n.z>-.12f) {
        // Snow banked at wall foot + overhanging roof cornice lip on eaves.
        ray dr; dr.origin = ground+n*.035f+float3(0.f,0.f,.01f);
        dr.direction = float3(0.f,0.f,-1.f); dr.min_distance = .005f; dr.max_distance = .30f;
        auto dh = coreMeet(dr, sceneAS);
        if (dh.type!=intersection_type::none && coreOptics(mesh[dh.geometry_id].albedo.w).x<.1f) {
            if (coreHit(mesh[dh.geometry_id], dh.primitive_id, dh.triangle_barycentric_coord).normal.z>.55f) {
                float bankH = (.15f+.16f*driftN)*min(snowCover, 1.45f);
                ledgeBank = smoothstep(bankH, bankH*.15f, dh.distance);
                driftPush = n*.45f;
            }
        }
        if (ledgeBank<.5f && p.z>.8f) {
            float capReach = (.09f+.09f*driftN)*min(snowCover, 1.45f);
            float3 roofProbe = ground-n*.05f+float3(0.f,0.f,capReach);
            ray ur; ur.origin = roofProbe; ur.direction = float3(0.f,0.f,-1.f); ur.min_distance = .002f; ur.max_distance = capReach+.035f;
            auto uh = coreMeet(ur, sceneAS);
            if (uh.type!=intersection_type::none && coreHit(mesh[uh.geometry_id], uh.primitive_id, uh.triangle_barycentric_coord).normal.z>.62f) {
                float3 openTop = emitterRay(roofProbe+float3(0.f,0.f,.03f), roofProbe+float3(0.f,0.f,16.f), sceneAS, mesh);
                if (max(openTop.r, max(openTop.g, openTop.b))>.45f) {
                    ledgeBank = max(ledgeBank, smoothstep(capReach, capReach*.20f, capReach-uh.distance+.018f));
                    driftPush = normalize(n+float3(0.f,0.f,.85f))*.55f;
                }
            }
        }
    }
    return {shelter,corner,ledgeBank,driftPush};
}
#endif

WHOLE inline void natureSurface(float3 p, float3 ground, float3 v, float3 px, float3 py, float foot,
                          float3 finishIn, bool figure, bool smoke, float transmission, float mirrorMode, float lies, float holds,
                          constant CoreView &view
#if !ASHEN_GL && ASHEN_RT
                          , CoreWorld sceneAS, const device CoreObject *mesh
#endif
                          , thread float3 &n, thread float3 &base, thread float &roughness, thread float &metalness,
                          thread float &refl, thread bool &unlit, thread float &oceanFoam, thread float &oceanCrest, thread bool &isOcean
#if !ASHEN_GL
                          , thread float &wetness
#endif
                          ) {
    float4 hdr = natRow(view, 0), w0 = natRow(view, 1), w1 = natRow(view, 2);
    bool waterSheet = holds>2.5f;
    isOcean = bool(NAT_SEA) && hdr.x>0.f && waterSheet && holds<3.5f;
    if (waterSheet) holds = 0.f;
    oceanFoam = 0.f; oceanCrest = 0.f;
    float oceanDepth = 30.f;
    bool underWater = natUnderWater(view);

#if NAT_SEA
    if (isOcean) {
        float3 wNorm = n;
        if (foot<3.5f) {
            natWaterDisplaceEx(float3(p.xy, w0.y), view.zenithAndTime.w, foot, view, true, wNorm, oceanFoam, oceanCrest, oceanDepth);
        } else {
            oceanFoam = smoothstep(.75f, 2.2f, hdr.x)*smoothstep(.15f, .55f, (p.z-w0.y)/max(hdr.x,.2f))*.55f;
        }
        float3 smoothN = normalize(mix(n, wNorm, .88f));
        float t = view.zenithAndTime.w, chopK = .45f+.65f*w0.x;
        float2 wf = w1.xy;
        // Domain-warped irrational-angle capillary wavelets: organic wind-ruffled water with ZERO comb pattern on calm lakes.
        float f0 = 1.f/(1.f+6.f*foot*foot), f1 = 1.f/(1.f+28.f*foot*foot);
        float calmTap = smoothstep(.04f, .36f, hdr.x);
        float wS = (.16f+.84f*calmTap)*min(hdr.x*1.35f, 1.25f)*chopK;
        float2 gCap = float2(0.f);
        if (f0>.01f && wS>.005f) {
            float2 xy0 = p.xy-wf*(.32f*t);
            float phW0 = .85f*sin(dot(float2(.41f, -.29f), xy0)+.7f*t)+.55f*cos(dot(float2(-.23f, .53f), xy0)-.5f*t);
            float2 k0 = float2(1.93f, 1.27f), k1 = float2(-1.41f, 2.31f), k2 = float2(2.77f, -1.89f);
            gCap += k0*(cos(dot(k0, xy0)+phW0-3.1f*t)*(.0085f*wS*f0))
                  + k1*(cos(dot(k1, xy0)-phW0*.8f+2.6f*t)*(.0072f*wS*f0))
                  + k2*(cos(dot(k2, xy0)+phW0*1.1f-2.3f*t)*(.0054f*wS*f0));
            if (f1>.01f && calmTap>.05f) {
                float2 xy1 = p.xy-wf*(.55f*t);
                float2 k3 = float2(4.63f, -3.17f), k4 = float2(-3.91f, -5.29f);
                gCap += k3*(cos(dot(k3, xy1)+phW0-5.4f*t)*(.0034f*calmTap*chopK*f1))
                      + k4*(cos(dot(k4, xy1)-phW0+6.1f*t)*(.0028f*calmTap*chopK*f1));
            }
        }
        n = normalize(smoothN-float3(gCap.x, gCap.y, 0.f));

        if (underWater) {
            float3 nUp = normalize(float3(n.xy, abs(n.z)));
            float3 refr = refract(-v, -nUp, 1.333f);
            float cosI = saturate(dot(refr, nUp)); // cosine on the air side, up to total reflection
            float fTir = (dot(refr,refr)>.5f && refr.z>0.f) ? saturate(.0204f+.9796f*pow(1.f-cosI,5.f)) : 1.f;
            float3 aboveLin = float3(0.f);
            if (fTir<.999f) {
                float3 envSrgb = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(saturate(refr.z), .58f));
#if ASHEN_GL
                if (view.daylight.x>0.f) envSrgb = pow(max(coreDaySky(refr, true), float3(0.f)), float3(1.f/2.2f));
#else
                if (ASHEN_SOLAR) envSrgb = pow(max(coreDaySky(refr, view, true), float3(0.f)), float3(1.f/2.2f));
#endif
                aboveLin = pow(max(envSrgb, float3(0.f)), float3(2.2f));
                float sunG = pow(saturate(dot(refr, view.directionAndPower.xyz)), 180.f);
                aboveLin += view.sunlightAndAmbient.xyz*(view.directionAndPower.w*2.4f*sunG);
            }
            float3 sunAmb = view.sunlightAndAmbient.xyz*min(1.5f, view.directionAndPower.w*.40f)+view.sunlightAndAmbient.w*.55f;
            float3 tirLin = float3(.009f,.064f,.102f)*sunAmb*(.55f+.45f*oceanFoam);
            float surfDist = length(view.eyeAndPlane.xyz-p);
            float3 uwSurf = mix(aboveLin, tirLin, fTir)*exp(-float3(.18f,.052f,.034f)*min(surfDist,32.f))
                          + float3(.008f,.055f,.088f)*sunAmb*(1.f-exp(-.07f*surfDist));
#if ASHEN_GL
            base = onScreen(clamp(uwSurf, float3(0.f), float3(.96f)));
#else
            base = onScreen(clamp(uwSurf, float3(0.f), float3(.96f)), view);
#endif
            unlit = true; refl = 0.f; metalness = 0.f; roughness = 1.f;
            return;
        }
        if (oceanFoam>.005f) {
            float2 fp = p.xy-wf*.42f*t;
            float2 fpR = float2(fp.x*.8f-fp.y*.6f, fp.x*.6f+fp.y*.8f);
            float n1 = natGrain(float3(fp*2.6f, .32f*t));
            float n2 = natGrain(float3(fpR*6.4f+7.3f, .48f*t));
            float lace = .58f*n1+.42f*n2;
            oceanFoam = saturate(oceanFoam*smoothstep(.24f, .78f, lace+.34f*oceanFoam));
        }
        float bedShare = saturate(w1.w)*(1.f-metalness)*smoothstep(.08f, .35f, hdr.x)*smoothstep(0.f, .18f, oceanDepth);
        if (oceanDepth<3.2f && bedShare>.01f) {
            float3 sandBed = float3(.24f,.185f,.125f)*(.88f+.24f*natGrain(float3(p.xy*1.6f, 3.f)));
            float3 transW = exp(-float3(.48f,.17f,.13f)*max(oceanDepth, .02f)*1.45f);
            base = mix(base, sandBed, transW*bedShare*(1.f-oceanFoam));
        }
        base = mix(base, float3(.86f,.90f,.93f), oceanFoam);
        float distVar = min(.16f, .016f*w0.x*smoothstep(1.5f, 18.f, foot*12.f));
        roughness = mix(max(finishIn.x, sqrt(distVar)), .62f, oceanFoam);
        refl *= (1.f-.88f*oceanFoam);
    }
#endif

    if (unlit || smoke) return;
#if ASHEN_GL || (!ASHEN_MATTER && !ASHEN_GROW)
    // Wet and darken rock ledges and cliff walls inside or sprayed by a falling-water volume (never flat pale dry shapes behind water).
    if (!isOcean && !figure && transmission<.05f && hdr.z>.5f) {
        int vStartF = 8+int(hdr.y+.5f);
        float4 fv3 = natRow(view, vStartF+3);
        if (fv3.w>=65536.f) {
            float4 fv0 = natRow(view, vStartF), fv1 = natRow(view, vStartF+1);
            float H = max(fv1.w, .2f), uF = (fv0.z-p.z)/H;
            if (uF>-.08f && uF<1.12f) {
                float rZone = max(fv0.w*12.f, 3.8f)+.18f*H;
                float2 dxy = p.xy-fv0.xy-fv1.xy*(.45f*saturate(uF));
                float fallWet = smoothstep(1.25f, .25f, dot(dxy, dxy)/(rZone*rZone))*smoothstep(-.08f, .06f, uF)*(1.f-smoothstep(.96f, 1.12f, uF));
                base *= mix(1.f, .32f, fallWet*(1.f-metalness));
                roughness = mix(roughness, .48f, .45f*fallWet);
#if !ASHEN_GL
                wetness = max(wetness,fallWet);
#endif
            }
        }
    }
#endif
    float snowCover = view.climate.w, rainWet = view.climate.z;
    bool road = false;                  // citySurface knows how water and snow lie on road and pavement. Only the rings are drawn here
#if ASHEN_CITY
    int part = int(round(abs(finishIn.z)*128.f))&15;
    road = part<2 || (part==6 && n.z>.7f);
#endif
    float4 pr2 = natRow(view, 6);
    float puddleCov = fract(pr2.w)*2.f;
    float2 wWind = view.climate.xy;

    // Settled snow: thick rounded caps on roofs, ledges, edges and branches, corner drifts, and fire-melt clearings.
    if (snowCover>.001f && !road && !isOcean && !figure && transmission<.05f) {
        float driftN = .54f*natGrain(p*1.05f+float3(4.1f,2.3f,0.f))+.30f*natGrain(p*3.2f+11.f)+.16f*natGrain(p*10.5f+23.f);
        float shelter = 1.f, corner = 0.f, ledgeBank = 0.f;
        float3 driftPush = float3(0.f);
        // Rounded snow cornice roll right at sharp upper edges (roof eaves, box tops, branches).
        float edgeCurv = saturate(length(fwidth(n))*.024f/max(foot, 1e-4f));
#if !ASHEN_GL && ASHEN_RT && !ASHEN_MATTER
        const NatLie lie = natLie(p,ground,n,wWind,driftN,snowCover,sceneAS,mesh);
        shelter = lie.shelter; corner = lie.corner; ledgeBank = lie.ledgeBank; driftPush = lie.driftPush;
#endif
        float shelterSoft = smoothstep(.08f, .72f, shelter+.24f*(driftN-.35f));
        float edgeCap = edgeCurv*smoothstep(.05f, .42f, n.z)*.52f;
#if ASHEN_GROW
        // Thick clumped snow pads resting on upper boughs and shelves with dark green shadowed undersides.
        float boughPad = .70f*natGrain(p*.95f+float3(2.1f,7.3f,4.9f))+.30f*natGrain(p*2.8f+11.f);
        float snowMask = shelterSoft*smoothstep(.34f, .76f, n.z)*smoothstep(.46f, .72f, boughPad+.24f*n.z)*saturate(snowCover*1.20f);
#else
        float topSnow = smoothstep(.22f, .48f, n.z+.18f*edgeCurv)*smoothstep(.40f-.14f*min(snowCover,1.4f), .66f-.10f*min(snowCover,1.4f), n.z+.34f*corner+.24f*(driftN-.45f)+edgeCap);
        float snowMask = shelterSoft*max(topSnow, ledgeBank*.92f)*saturate(snowCover*1.15f);
#endif

        // Fire clearings melt snow organically with a dark wet margin.
        float meltWet = 0.f;
        int vStart = 8+int(hdr.y+.5f), nVols = min(int(hdr.z+.5f), 16);
        for (int vi=0; vi<nVols && snowMask>.001f; ++vi) {
            float4 v0 = natRow(view, vStart+4*vi), v2 = natRow(view, vStart+4*vi+2);
            if (v2.y>.05f) {
                float3 warpP = p+(float3(natGrain(p*1.25f+3.1f), natGrain(p*1.25f+19.7f), 0.f)-.5f)*(v0.w*1.65f)
                                +(float3(natGrain(p*3.4f+7.3f), natGrain(p*3.4f+29.1f), 0.f)-.5f)*(v0.w*.72f);
                float rMelt = v0.w*(2.45f+1.40f*v2.y), df = length(warpP-v0.xyz);
                float keep = smoothstep(rMelt*.62f, rMelt*1.14f, df);
                meltWet = max(meltWet, (1.f-keep)*smoothstep(rMelt*1.28f, rMelt*.72f, df));
                snowMask *= keep;
            }
        }
        if (meltWet>.01f) {
            base *= 1.f-.42f*meltWet*(1.f-metalness);
            roughness = mix(roughness, .14f, .62f*meltWet);
#if !ASHEN_GL
            wetness = max(wetness,meltWet);
#endif
        }
        if (snowMask>.005f) {
            float fine = (natGrain(p*26.f)-.5f)*(1.f-smoothstep(.04f,.22f,foot*26.f));
            float sparkle = smoothstep(.78f,.96f,natGrain(p*95.f+v*.4f))*(1.f-smoothstep(.015f,.07f,foot*20.f));
            float3 pillowN = normalize(mix(n, normalize(float3(0.f,0.f,1.f)+driftPush), (.48f+.22f*edgeCurv)*snowMask*saturate(.32f+corner+ledgeBank+edgeCurv)));
            float eS = max(.015f, .4f*foot);
            float dX = natGrain((p+float3(eS,0.f,0.f))*1.6f)-natGrain(p*1.6f);
            float dY = natGrain((p+float3(0.f,eS,0.f))*1.6f)-natGrain(p*1.6f);
            pillowN = normalize(pillowN-float3(dX,dY,0.f)*(.022f*snowMask/eS));
            n = normalize(mix(n, pillowN, snowMask));
            float3 coatRgb = (pr2.r+pr2.g+pr2.b)>1e-4f ? pr2.rgb : float3(.86f,.91f,.97f);
            base = mix(base, coatRgb*(.95f+.08f*driftN+.22f*sparkle+.04f*fine), snowMask);
            roughness = mix(roughness, max(.22f, .74f-.45f*sparkle), snowMask);
            metalness *= (1.f-snowMask);
            refl *= (1.f-snowMask);
        }
    }

    // Rain wetness, analytical wet glass rivulets/droplets, water impact rings, and puddles.
    if (rainWet>.001f) {
        float t = view.zenithAndTime.w;
        float rainRate = max(view.calendar.w, natRow(view, 4).x);
        if (transmission>.08f) {
#if ASHEN_GL || !ASHEN_MATTER
            n = natWetGlassNormal(n, p, t, foot, rainWet);
#if !ASHEN_GL
            wetness = max(wetness,rainWet);
#endif
            roughness = max(roughness, .048f*saturate(rainWet));
#endif
        } else if (waterSheet) { // water gets no wetter. Rain rings it
            if (rainRate>.01f) {
                float2 rg = natRainRingsGrad(p.xy, t, foot, rainRate)*(1.f-.8f*oceanFoam);
                n = normalize(n-float3(rg.x, rg.y, 0.f));
            }
        } else {
            float rShelter = 1.f;
#if !ASHEN_GL && ASHEN_RT && !ASHEN_MATTER
            if (n.z>.65f && length(view.eyeAndPlane.xyz-p)<22.f) {
                float3 upRain = normalize(float3(-.12f*wWind.x, -.12f*wWind.y, 1.f));
                float3 rVis = emitterRay(ground+n*.012f, ground+n*.012f+upRain*16.f, sceneAS, mesh);
                rShelter = max(rVis.r, max(rVis.g, rVis.b));
            }
#endif
            float wetS = saturate(rainWet*(.22f+.78f*rShelter)*saturate(n.z*.65f+.65f));
            float porousK = saturate((roughness-.18f)*1.4f)*(1.f-metalness);
            float pud = road ? 1.f-smoothstep(.03f,.12f,roughness) : 0.f;
            // Water stands on hard ground, in its low places. Things drain, and litter, moss and sand drink it.
            float drinks = holds>.5f ? saturate(2.f-holds) : 0.f;
            if (!road) {
                base *= mix(1.f, .44f+.28f*(1.f-porousK), wetS*porousK);
                roughness = mix(roughness, .11f, .68f*wetS);
                roughness = max(roughness, .42f*drinks*wetS); // where it soaks in, it gleams in specks and not as a sheet
                if (lies>.5f) refl = max(refl, .22f*wetS*(1.f-drinks));
                if (puddleCov>.01f && holds>1.02f && n.z>.92f && rShelter>.15f) {
                    float pNoise = .66f*natGrain(float3(p.xy*.24f,5.1f))+.34f*natGrain(float3(p.xy*.85f+13.f,2.7f));
                    float thresh = .63f-.22f*min(puddleCov, 1.35f)+.36f*(2.f-holds);
                    float dampRim = smoothstep(thresh-.08f, thresh, pNoise)*smoothstep(.92f,.985f,n.z)*rShelter;
                    pud = smoothstep(thresh, thresh+.028f, pNoise)*smoothstep(.92f,.985f,n.z)*rShelter;
                    if (dampRim>.01f) base *= (1.f-.26f*dampRim*(1.f-pud));
                }
            }
#if !ASHEN_GL
            wetness = max(wetness,max(wetS,pud));
#endif
            if (pud>.01f) {
                float2 rg = rainRate>.01f ? natRainRingsGrad(p.xy, t, foot, rainRate)*1.25f : float2(0.f);
                n = normalize(mix(n, normalize(float3(-rg.x, -rg.y, 1.f)), pud*.98f));
                if (!road) {
                    base = mix(base, base*.46f, pud);
                    roughness = mix(roughness, .018f, pud);
                    refl = mix(refl, 1.f, pud);
                }
            }
        }
    }
}

inline float3 natureCrestLight(float3 light, float3 v, float3 energy, float lit, float oceanFoam, float oceanCrest) {
    if (oceanCrest<=.01f || oceanFoam>=.92f) return float3(0.f);
    float backLit = pow(saturate(dot(-light, v)*.72f+.35f), 2.8f)*(1.f-oceanFoam);
    return energy*(lit*.5f+.5f)*float3(.018f,.16f,.15f)*oceanCrest*(.14f+.86f*backLit);
}
// END NATURE_SURF

#if !ASHEN_GL
#if ASHEN_RT
#define NAT_REFLECT if (glossy && !inside) natureReflect(from, dir, found ? hit.distance : 2500.f, dice, view, shadow, sceneAS, mesh, endL);
#define NAT_SURFACE float natFoam=0.f, natCrest=0.f; bool natOcean=false; natureSurface(p, ground, v, px, py, footprint, in.finish, figure, smoke, transmission, mirrorMode, in.lies, in.holds, view, sceneAS, mesh, n, base, roughness, metalness, in.reflection, unlit, natFoam, natCrest, natOcean, wetness); pool = pool || (mirrorMode>0.f && in.reflection>0.f && in.lies>.5f);
#define NAT_AIR c.rgb = natureAirPass(depth, at, ndc, eye, view, shadow, sceneAS, mesh, c.rgb);
#else
#define NAT_REFLECT
#define NAT_SURFACE float natFoam=0.f, natCrest=0.f; bool natOcean=false; natureSurface(p, p, v, px, py, footprint, in.finish, figure, smoke, transmission, mirrorMode, in.lies, in.holds, view, n, base, roughness, metalness, in.reflection, unlit, natFoam, natCrest, natOcean, wetness); pool = pool || (mirrorMode>0.f && in.reflection>0.f && in.lies>.5f);
#define NAT_AIR c.rgb = natureAirPass(depth, at, ndc, eye, view, shadow, c.rgb);
#endif
#define NAT_SHADOW if (!unlit && spread<=0.f && lit>0.f) lit *= natureVolumeShadow(p+n*.01f, light, view);
#define NAT_CREST if (natOcean) radiance += natureCrestLight(light, v, emitter.energy, lit, natFoam, natCrest);
#define NAT_UP (natOcean ? n : in.normal)
#endif
#if ASHEN_SHINING // light lies on snow, no snow lies on light
#undef NAT_SURFACE
#define NAT_SURFACE float natFoam=0.f, natCrest=0.f; bool natOcean=false;
#endif
#else
#define NAT_REFLECT
#define NAT_SURFACE
#define NAT_SHADOW
#define NAT_CREST
#define NAT_UP in.normal
#define NAT_AIR
#endif
