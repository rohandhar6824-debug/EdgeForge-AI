// Independent scalar calculation for the two-column control. No ORT or model input.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  std::cout << "bits,block,level,peak,first,second,winner\n";
  for (int bits : {4, 8}) {
    for (int length : {32, 128}) {
      for (int level = 0; level <= 4; ++level) {
        for (int pos : {-1, length - 1, length}) {
          std::vector<double> x(2 * length);
          x[0] = 3.0 / 4.0;
          x[1] = 3.0 / 8.0;
          if (pos >= 0) x[pos] = 127.0;
          const char* location = pos == -1 ? "none" : (pos < length ? "inside" : "outside");
          if (level == 4) {
            for (int j : {0, length}) {
              double peak = 0.0;
              for (int i = j; i < j + length; ++i) peak = std::max(peak, std::abs(x[i]));
              if (!peak) continue;
              const double quantum = peak / 127.0;
              for (int i = j; i < j + length; ++i)
                x[i] = std::nearbyint(x[i] / quantum) * quantum;
            }
          }
          // Exact sparse columns (1, 0, ...) and (0, 3, ...) fit either bit width.
          const std::array<double, 2> y{x[0], 3 * x[1]};
          const int winner = static_cast<int>(y[1] > y[0]);
          std::cout << bits << ',' << length << ',' << level << ',' << location << ','
                    << y[0] << ',' << y[1] << ',' << winner << '\n';
        }
      }
    }
  }
}
