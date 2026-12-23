package demo.app;

import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

class MeterTest {

    @Test
    void theNumbersArePossible() {
        var meter = Meter.open("");
        Assumptions.assumeTrue(meter != null, "needs an NVIDIA GPU");
        var use = meter.read();
        assertTrue(use.busy() >= -1 && use.busy() <= 100, use.toString());
        assertTrue(use.game() >= -1 && use.game() <= 100, use.toString());
        assertTrue(use.usedMegabytes() > 0 && use.usedMegabytes() <= use.megabytes(), use.toString());
        assertTrue(use.degrees() > 0 && use.degrees() < 120, use.toString());
    }
}
