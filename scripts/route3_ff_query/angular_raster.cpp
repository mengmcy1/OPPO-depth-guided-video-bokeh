// CPU reference. Rasterize triangles in camera coordinates on a sensor
// grid, with perspective-correct visibility, no backface culling, unit
// box pixel filter. Each entry is a foreground sub-sample count.
// Build with c++ -O3 -std=c++17 -fPIC -shared angular_raster.cpp -o coverage.so.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct Point {
    double x, y, z;
};
constexpr double near_plane = 1.e-5;

int clip(const Point* src, Point* dst) {
    int n = 0;
    Point a = src[2];
    for (int i = 0; i < 3; ++i) {
        Point b = src[i];
        if ((a.z >= near_plane) != (b.z >= near_plane)) {
            double u = (near_plane - a.z) / (b.z - a.z);
            dst[n++] = {a.x + u * (b.x - a.x), a.y + u * (b.y - a.y), near_plane};
        }
        if (b.z >= near_plane) dst[n++] = b;
        a = b;
    }
    return n;
}

void raster(Point a, Point b, Point c, bool front, int n, float* buffer) {
    // Pixel samples are at integer coordinates after applying -0.5.
    // Scan each triangle row once. Inverse z is affine in screen x, y.
    if (a.y > b.y) std::swap(a,b);
    if (b.y > c.y) std::swap(b,c);
    if (a.y > b.y) std::swap(a,b);
    if (c.y < 0 || a.y > n-1 || c.y <= a.y ||
        std::max({a.x,b.x,c.x}) < 0 || std::min({a.x,b.x,c.x}) > n-1) return;
    double det = (b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x);
    if (std::abs(det) < 1.e-18) return;
    double dx = ((b.z-a.z)*(c.y-a.y) - (b.y-a.y)*(c.z-a.z)) / det;
    double dy = ((b.x-a.x)*(c.z-a.z) - (b.z-a.z)*(c.x-a.x)) / det;
    int y0 = int(std::ceil(std::max(0.,a.y)));
    int y1 = int(std::floor(std::min(double(n-1),c.y)));
    for(int y=y0; y<=y1; ++y) {
        Point u = y < b.y ? a : b;
        Point v = y < b.y ? b : c;
        if (v.y <= u.y) {
            u = a;
            v = b;
        }
        double l = a.x + (c.x - a.x) * ((y-a.y)/(c.y-a.y));
        double r = u.x + (v.x - u.x) * ((y-u.y)/(v.y-u.y));
        if (l > r) std::swap(l,r);
        constexpr double eps = 1.e-8;
        if (l > n-1+eps || r < -eps) continue;
        int x0 = int(std::ceil(std::max(0.,l-eps)));
        int x1 = int(std::floor(std::min(double(n-1),r+eps)));
        float* row = buffer + n*y;
        const double z0 = a.z+(y-a.y)*dy+(x0-a.x)*dx;
        for (int x=x0; x<=x1; ++x) {
            float inv = float(z0 + (x-x0)*dx);
            if (inv > std::abs(row[x])) row[x] = front ? inv : -inv;
        }
    }
}
} // namespace

extern "C" int coverage(int vertices, const double* xyz, int triangles, const int32_t* index,
                         const uint8_t* fg, int size, int grid, double fx, double fy,
                         double cx, double cy, double ax, double ay, double focus,
                         uint16_t* counts) {
    if (size<1 || size>1024 || grid<1 || grid>16 || vertices<1 || triangles<1 ||
        focus<=0 || fx<=0 || fy<=0) return -1;
    const int n = size*grid;
    std::vector<float> surface(n*n,0.f);
    std::vector<Point> world(vertices);
    for(int i=0; i<vertices; ++i) {
        world[i] = {xyz[3*i]-ax, xyz[3*i+1]-ay, xyz[3*i+2]};
    }
    for (int t=0; t<triangles; ++t) {
        Point tri[3], points[4];
        for(int j=0; j<3; ++j) {
            int i=index[3*t+j];
            if(i<0 || i>=vertices) return -2;
            tri[j]=world[i];
        }
        int m=clip(tri,points);
        for(int j=0; j<m; ++j) {
            auto& p=points[j];
            // Lens translation and sensor shift cancel at the focus.
            p.x=(fx*(p.x/p.z+ax/focus)+cx)*grid-0.5;
            p.y=(fy*(p.y/p.z+ay/focus)+cy)*grid-0.5;
            p.z=1./p.z;
        }
        for(int j=2; j<m; ++j)
            raster(points[0],points[j-1],points[j],fg[t]!=0,n,surface.data());
    }
    std::fill_n(counts,size*size,uint16_t(0));
    for (int y=0; y<n; ++y) {
        const auto* row=surface.data()+n*y;
        auto* line=counts+(y/grid)*size;
        for (int x=0; x<size; ++x) {
            int sum=0;
            for(int j=0; j<grid; ++j) sum+=row[x*grid+j]>0;
            line[x]+=uint16_t(sum);
        }
    }
    return 0;
}
